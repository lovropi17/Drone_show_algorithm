"""
drone_show_ros2_cvorovi.py - ROS 2 čvorovi sustava za predstavu dronova
(diplomski rad, FSB Zagreb, 2026.).

    show_conductor   - dirigent: izrađuje plan i objavljuje reference i boje
    swarm_controller - regulator roja: naredbe brzine za Gazebo
    gazebo_leds      - boje LED kugli u Gazebu
    led_visualizer   - prikaz dronova i boja u RViz2
    flight_logger    - zapis leta u CSV (uz JSON s parametrima predstave)

Koristi jezgru iz datoteke drone_show_jezgra.py, koja mora biti u istoj mapi.
Čvor se pokreće imenom, npr.:
    python3 drone_show_ros2_cvorovi.py show_conductor --ros-args -p use_sim_time:=true
"""


import json
import os
import sys
from datetime import datetime

import numpy as np
import rclpy
from geometry_msgs.msg import Transform, Twist
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from ros_gz_interfaces.msg import Entity, MaterialColor
from std_msgs.msg import Bool, ColorRGBA
from trajectory_msgs.msg import MultiDOFJointTrajectory, MultiDOFJointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray

from drone_show_jezgra import (
    MATERIAL_COLOR_TOPIC, OdomFrameFix, build_show, drone_name, led_name,
    start_formation, velocity_command, world_to_body,
)


# ============================================================================
# ČVOR show_conductor
# ============================================================================
# Čvor 'show_conductor' (dirigent predstave).
#
# Na početku izračuna plan predstave (isti kod kao offline: dodjela, putanje,
# provjera razmaka, svjetla). Zatim u stalnom ritmu objavljuje:
#     /swarm/setpoints  (trajectory_msgs/MultiDOFJointTrajectory)
#         referentni položaj, brzinu i ubrzanje SVIH dronova za trenutak t
#     /drone_i/led      (std_msgs/ColorRGBA)
#         boju LED-a svakog drona za isti trenutak t
#     /show/finished    (std_msgs/Bool) jednom, na kraju predstave
#
# Položaj i boja računaju se iz istog vremena t i istog plana, pa su gibanje i
# svjetlo sinkronizirani po konstrukciji. Vrijeme je simulacijsko (use_sim_time),
# pa predstava ostaje usklađena i kad Gazebo radi sporije od stvarnog vremena.


class ShowConductor(Node):
    def __init__(self):
        super().__init__("show_conductor")
        self.declare_parameter("n_drones", 25)
        self.declare_parameter("show", "demo")
        self.declare_parameter("rate", 20.0)
        self.declare_parameter("start_delay", 5.0)
        self.declare_parameter("d_safe", 1.5)
        self.declare_parameter("v_max", 3.0)
        self.declare_parameter("a_max", 1.5)

        n = int(self.get_parameter("n_drones").value)
        show = str(self.get_parameter("show").value)
        rate = float(self.get_parameter("rate").value)
        self.start_delay = float(self.get_parameter("start_delay").value)

        self.plan = build_show(show, n,
                               d_safe=float(self.get_parameter("d_safe").value),
                               v_max=float(self.get_parameter("v_max").value),
                               a_max=float(self.get_parameter("a_max").value))
        for line in self.plan.report_lines():
            self.get_logger().info(line)
        if not self.plan.safe:
            self.get_logger().warning("Plan NE zadovoljava sigurnu udaljenost!")

        self.names = [drone_name(i) for i in range(n)]
        self.sp_pub = self.create_publisher(MultiDOFJointTrajectory, "/swarm/setpoints", 10)
        self.led_pubs = [self.create_publisher(ColorRGBA, f"/{nm}/led", 10) for nm in self.names]
        self.done_pub = self.create_publisher(Bool, "/show/finished", 10)

        self.t_ref = None
        self.finished = False
        self.last_segment = -1
        self.timer = self.create_timer(1.0 / rate, self.tick)
        self.get_logger().info("Čekam simulacijsko vrijeme (/clock) ...")

    def tick(self):
        now = self.get_clock().now()
        if now.nanoseconds == 0:          # Gazebo još nije poslao /clock
            return
        if self.t_ref is None:
            self.t_ref = now
            self.get_logger().info(f"Predstava počinje za {self.start_delay:.1f} s "
                                   f"(trajanje {self.plan.duration:.1f} s).")

        t_show = (now - self.t_ref).nanoseconds * 1e-9 - self.start_delay
        t = min(max(t_show, 0.0), self.plan.duration)
        st = self.plan.state(t)

        if st.segment != self.last_segment and t_show >= 0.0:
            self.last_segment = st.segment
            seg = self.plan.segments[st.segment]
            self.get_logger().info(f"[t = {t:6.1f} s] {seg.kind}: {seg.label}")

        msg = MultiDOFJointTrajectory()
        msg.header.stamp = now.to_msg()
        msg.header.frame_id = "world"
        msg.joint_names = self.names
        pt = MultiDOFJointTrajectoryPoint()
        for i in range(self.plan.n):
            tr = Transform()
            tr.translation.x, tr.translation.y, tr.translation.z = map(float, st.pos[i])
            tr.rotation.w = 1.0
            vel = Twist()
            vel.linear.x, vel.linear.y, vel.linear.z = map(float, st.vel[i])
            acc = Twist()
            acc.linear.x, acc.linear.y, acc.linear.z = map(float, st.acc[i])
            pt.transforms.append(tr)
            pt.velocities.append(vel)
            pt.accelerations.append(acc)
        pt.time_from_start = Duration(nanoseconds=int(t * 1e9)).to_msg()
        msg.points = [pt]
        self.sp_pub.publish(msg)

        for i, pub in enumerate(self.led_pubs):
            r, g, b = map(float, st.col[i])
            pub.publish(ColorRGBA(r=r, g=g, b=b, a=1.0))

        if t_show >= self.plan.duration and not self.finished:
            self.finished = True
            self.done_pub.publish(Bool(data=True))
            self.get_logger().info("Predstava je završena.")


def main_show_conductor(args=None):
    rclpy.init(args=args)
    node = ShowConductor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()





# ============================================================================
# ČVOR swarm_controller
# ============================================================================
# Čvor 'swarm_controller' (regulator roja).
#
# Za svaki dron zatvara petlju po položaju:
#     ulazi:  /swarm/setpoints            referenca iz dirigenta (položaj, brzina)
#             /model/drone_i/odometry     stvarni položaj iz Gazeba (nav_msgs/Odometry)
#     izlaz:  /model/drone_i/cmd_vel      naredba brzine za Gazebo (geometry_msgs/Twist)
#
# Zakon upravljanja je u datoteci drone_show_jezgra.py (dio control) (P regulator + unaprijedna veza).
# U stvarnom sustavu ovaj bi dio radio na računalu svakog drona.


class SwarmController(Node):
    def __init__(self):
        super().__init__("swarm_controller")
        self.declare_parameter("n_drones", 25)
        self.declare_parameter("d_safe", 1.5)
        self.declare_parameter("kp", 1.5)
        self.declare_parameter("v_max", 5.0)
        self.declare_parameter("rate", 50.0)

        self.n = int(self.get_parameter("n_drones").value)
        self.kp = float(self.get_parameter("kp").value)
        self.v_max = float(self.get_parameter("v_max").value)
        rate = float(self.get_parameter("rate").value)
        d_safe = float(self.get_parameter("d_safe").value)

        self.names = [drone_name(i) for i in range(self.n)]
        self.expected = start_formation(self.n, d_safe).points
        self.frame_fix = OdomFrameFix(self.expected)
        self.pos = np.zeros((self.n, 3))
        self.quat = np.tile([0.0, 0.0, 0.0, 1.0], (self.n, 1))
        self.have = np.zeros(self.n, dtype=bool)
        self.ref_pos = None
        self.ref_vel = None
        self.order = None

        for i, nm in enumerate(self.names):
            self.create_subscription(Odometry, f"/model/{nm}/odometry",
                                     lambda msg, i=i: self.on_odom(i, msg), 10)
        self.create_subscription(MultiDOFJointTrajectory, "/swarm/setpoints", self.on_setpoints, 10)
        self.cmd_pubs = [self.create_publisher(Twist, f"/model/{nm}/cmd_vel", 10)
                         for nm in self.names]
        self.timer = self.create_timer(1.0 / rate, self.tick)
        self.get_logger().info(f"Regulator za {self.n} dronova (Kp = {self.kp}, "
                               f"v_max = {self.v_max} m/s, {rate:.0f} Hz).")

    def on_odom(self, i, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.pos[i] = self.frame_fix.correct(i, (p.x, p.y, p.z))
        self.quat[i] = (q.x, q.y, q.z, q.w)
        if not self.have[i]:
            self.have[i] = True
            if i == 0 and self.frame_fix.relative:
                self.get_logger().info("Odometrija je relativna na početni položaj - "
                                       "dodajem početne položaje.")
            d = np.linalg.norm(self.pos[i] - self.expected[i])
            if d > 1.0:
                self.get_logger().warning(
                    f"{self.names[i]}: odometrija javlja {np.round(self.pos[i], 2)}, a očekivani "
                    f"početni položaj je {np.round(self.expected[i], 2)}. Provjeri jesu li n_drones "
                    f"i d_safe isti u svim čvorovima i u generiranom svijetu.")
            if self.have.all():
                self.get_logger().info("Primljena odometrija svih dronova.")

    def on_setpoints(self, msg):
        if not msg.points:
            return
        if self.order is None:
            index = {nm: k for k, nm in enumerate(msg.joint_names)}
            missing = [nm for nm in self.names if nm not in index]
            if missing:
                self.get_logger().error(f"U referenci nedostaju dronovi: {missing[:5]} ...")
                return
            self.order = np.array([index[nm] for nm in self.names])
        pt = msg.points[0]
        P = np.array([[t.translation.x, t.translation.y, t.translation.z] for t in pt.transforms])
        if pt.velocities:
            V = np.array([[v.linear.x, v.linear.y, v.linear.z] for v in pt.velocities])
        else:
            V = np.zeros_like(P)
        self.ref_pos = P[self.order]
        self.ref_vel = V[self.order]

    def tick(self):
        if self.ref_pos is None:
            return
        for i in np.nonzero(self.have)[0]:
            v_world = velocity_command(self.pos[i], self.ref_pos[i], self.ref_vel[i],
                                       self.kp, self.v_max)
            vx, vy, vz = world_to_body(self.quat[i], v_world)
            cmd = Twist()
            cmd.linear.x, cmd.linear.y, cmd.linear.z = float(vx), float(vy), float(vz)
            self.cmd_pubs[i].publish(cmd)


def main_swarm_controller(args=None):
    rclpy.init(args=args)
    node = SwarmController()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()





# ============================================================================
# ČVOR gazebo_leds
# ============================================================================
# Čvor 'gazebo_leds' - prikaz boja LED-ova u Gazebu.
#
# Prima boju LED-a svakog drona od dirigenta i šalje je Gazebu kao novu boju
# materijala LED kugle tog drona:
#     ulaz:  /drone_i/led                       (std_msgs/ColorRGBA, od show_conductor)
#     izlaz: /world/drone_show/material_color   (ros_gz_interfaces/MaterialColor)
#            -> most ros_gz_bridge -> Gazebo (sustav UserCommands mijenja materijal)
#
# Boja se šalje kao 'emissive' (svjetlo koje kugla sama zrači), pa LED svijetli i
# u tamnoj sceni. Svaka promjena boje u Gazebu je promjena materijala, što je na
# slabijem računalu (softversko crtanje) skupo. Zato se boja pojedinog drona šalje
# najviše 'rate' puta u sekundi (zadano 3) i samo kad se primjetno promijeni (prag
# 'threshold'); svake 2 s šalje se ponovno za svaki slučaj. Brzi efekti zato u Gazebu
# izgledaju grublje nego u RViz2, gdje se boje prikazuju 20 puta u sekundi.
#
# U stvarnom sustavu ovo je upravljački sklop LED modula na svakom dronu.


def _rgba(r, g, b):
    return ColorRGBA(r=float(r), g=float(g), b=float(b), a=1.0)


class GazeboLeds(Node):
    def __init__(self):
        super().__init__("gazebo_leds")
        self.declare_parameter("n_drones", 25)
        self.declare_parameter("rate", 3.0)
        self.declare_parameter("threshold", 0.08)
        self.declare_parameter("refresh", 2.0)

        self.n = int(self.get_parameter("n_drones").value)
        rate = float(self.get_parameter("rate").value)
        self.threshold = float(self.get_parameter("threshold").value)
        self.refresh = float(self.get_parameter("refresh").value)

        self.col = [None] * self.n          # zadnja boja od dirigenta
        self.sent = [None] * self.n         # zadnja boja poslana Gazebu
        self.sent_t = [0.0] * self.n
        for i in range(self.n):
            self.create_subscription(ColorRGBA, f"/{drone_name(i)}/led",
                                     lambda m, i=i: self.on_led(i, m), 10)
        self.pub = self.create_publisher(MaterialColor, MATERIAL_COLOR_TOPIC, 100)
        self.timer = self.create_timer(1.0 / rate, self.tick)
        self.get_logger().info(f"Boje LED-ova za {self.n} dronova idu u Gazebo "
                               f"({MATERIAL_COLOR_TOPIC}, najviše {rate:.0f} Hz po dronu).")

    def on_led(self, i, msg):
        self.col[i] = (msg.r, msg.g, msg.b)

    def tick(self):
        now = self.get_clock().now()
        t = now.nanoseconds * 1e-9
        stamp = now.to_msg()
        for i in range(self.n):
            c = self.col[i]
            if c is None:
                continue
            prev = self.sent[i]
            changed = prev is None or max(abs(a - b) for a, b in zip(c, prev)) > self.threshold
            if not changed and t - self.sent_t[i] < self.refresh:
                continue
            r, g, b = c
            msg = MaterialColor()
            msg.header.stamp = stamp
            msg.entity.name = led_name(i)
            msg.entity.type = Entity.VISUAL
            msg.entity_match = MaterialColor.ALL
            msg.emissive = _rgba(r, g, b)
            msg.diffuse = _rgba(0.4 * r, 0.4 * g, 0.4 * b)
            msg.ambient = _rgba(0.4 * r, 0.4 * g, 0.4 * b)
            msg.specular = _rgba(0.0, 0.0, 0.0)
            msg.shininess = 0.0
            self.pub.publish(msg)
            self.sent[i] = c
            self.sent_t[i] = t


def main_gazebo_leds(args=None):
    rclpy.init(args=args)
    node = GazeboLeds()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()





# ============================================================================
# ČVOR led_visualizer
# ============================================================================
# Čvor 'led_visualizer' - prikaz dronova i boja LED-ova u RViz2.
#
# Gazebo prikazuje gibanje dronova, a boje LED-ova prikazuju se u RViz2: svaki
# dron je kugla na svom STVARNOM položaju (iz Gazebo odometrije) obojena bojom
# koju je dirigent poslao njegovom LED-u.
#     ulazi: /model/drone_i/odometry, /drone_i/led
#     izlaz: /swarm/markers (visualization_msgs/MarkerArray)


OFF = (0.25, 0.25, 0.3)


class LedVisualizer(Node):
    def __init__(self):
        super().__init__("led_visualizer")
        self.declare_parameter("n_drones", 25)
        self.declare_parameter("rate", 20.0)
        self.declare_parameter("scale", 0.6)
        self.declare_parameter("d_safe", 1.5)
        self.n = int(self.get_parameter("n_drones").value)
        self.frame_fix = OdomFrameFix(
            start_formation(self.n, float(self.get_parameter("d_safe").value)).points)
        self.scale = float(self.get_parameter("scale").value)
        rate = float(self.get_parameter("rate").value)

        self.pos = [None] * self.n
        self.col = [(0.0, 0.0, 0.0)] * self.n
        for i in range(self.n):
            nm = drone_name(i)
            self.create_subscription(Odometry, f"/model/{nm}/odometry",
                                     lambda m, i=i: self.on_odom(i, m), 10)
            self.create_subscription(ColorRGBA, f"/{nm}/led",
                                     lambda m, i=i: self.on_led(i, m), 10)
        self.pub = self.create_publisher(MarkerArray, "/swarm/markers", 10)
        self.timer = self.create_timer(1.0 / rate, self.tick)

    def on_odom(self, i, msg):
        p = msg.pose.pose.position
        self.pos[i] = tuple(float(c) for c in self.frame_fix.correct(i, (p.x, p.y, p.z)))

    def on_led(self, i, msg):
        self.col[i] = (msg.r, msg.g, msg.b)

    def _marker(self, i, ns, pos, rgb, scale, alpha, stamp):
        m = Marker()
        m.header.frame_id = "world"
        m.header.stamp = stamp
        m.ns = ns
        m.id = i
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = pos
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = scale
        m.color.r, m.color.g, m.color.b = (float(c) for c in rgb)
        m.color.a = alpha
        return m

    def tick(self):
        stamp = self.get_clock().now().to_msg()
        arr = MarkerArray()
        for i in range(self.n):
            if self.pos[i] is None:
                continue
            on = max(self.col[i]) > 0.06
            rgb = self.col[i] if on else OFF
            arr.markers.append(self._marker(i, "led", self.pos[i], rgb, self.scale, 1.0, stamp))
            arr.markers.append(self._marker(i, "sjaj", self.pos[i], rgb, 2.4 * self.scale,
                                            0.25 if on else 0.0, stamp))
        self.pub.publish(arr)


def main_led_visualizer(args=None):
    rclpy.init(args=args)
    node = LedVisualizer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()





# ============================================================================
# ČVOR flight_logger
# ============================================================================
# Čvor 'flight_logger' - zapisuje stvarne položaje dronova iz Gazeba u CSV.
#
# Svaki redak: t_sim, t_show, x_0, y_0, z_0, x_1, ... (svi dronovi u istom retku).
# Uz CSV sprema se i .json s parametrima predstave, pa skripta evaluate_log.py
# može ponovno izgraditi isti plan i izračunati metrike za Gazebo let.


class FlightLogger(Node):
    def __init__(self):
        super().__init__("flight_logger")
        self.declare_parameter("n_drones", 25)
        self.declare_parameter("show", "demo")
        self.declare_parameter("d_safe", 1.5)
        self.declare_parameter("v_max", 3.0)
        self.declare_parameter("a_max", 1.5)
        self.declare_parameter("rate", 20.0)
        self.declare_parameter("log_dir", "~/drone_show_logs")

        self.n = int(self.get_parameter("n_drones").value)
        show = str(self.get_parameter("show").value)
        rate = float(self.get_parameter("rate").value)
        log_dir = os.path.expanduser(str(self.get_parameter("log_dir").value))
        os.makedirs(log_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = os.path.join(log_dir, f"let_{show}_{self.n}_{stamp}")
        self.csv_path = base + ".csv"

        meta = dict(show=show, n_drones=self.n,
                    d_safe=float(self.get_parameter("d_safe").value),
                    v_max=float(self.get_parameter("v_max").value),
                    a_max=float(self.get_parameter("a_max").value),
                    csv=os.path.basename(self.csv_path), created=stamp)
        with open(base + ".json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        self.file = open(self.csv_path, "w", encoding="utf-8")
        cols = ["t_sim", "t_show"] + [f"{a}_{i}" for i in range(self.n) for a in "xyz"]
        self.file.write(",".join(cols) + "\n")
        self.rows = 0

        self.frame_fix = OdomFrameFix(start_formation(self.n, meta["d_safe"]).points)
        self.pos = [None] * self.n
        self.t_show = None
        self.last_logged = None
        for i in range(self.n):
            self.create_subscription(Odometry, f"/model/{drone_name(i)}/odometry",
                                     lambda m, i=i: self.on_odom(i, m), 10)
        self.create_subscription(MultiDOFJointTrajectory, "/swarm/setpoints", self.on_sp, 10)
        self.timer = self.create_timer(1.0 / rate, self.tick)
        self.get_logger().info(f"Zapisujem let u {self.csv_path}")

    def on_odom(self, i, msg):
        p = msg.pose.pose.position
        self.pos[i] = tuple(float(c) for c in self.frame_fix.correct(i, (p.x, p.y, p.z)))

    def on_sp(self, msg):
        if msg.points:
            d = msg.points[0].time_from_start
            self.t_show = d.sec + d.nanosec * 1e-9

    def tick(self):
        if self.t_show is None or any(p is None for p in self.pos):
            return
        if self.last_logged is not None and self.t_show <= self.last_logged + 1e-9:
            return                       # prije početka i nakon kraja predstave t se ne mijenja
        self.last_logged = self.t_show
        t_sim = self.get_clock().now().nanoseconds * 1e-9
        vals = [f"{t_sim:.3f}", f"{self.t_show:.3f}"]
        for p in self.pos:
            vals.extend(f"{c:.4f}" for c in p)
        self.file.write(",".join(vals) + "\n")
        self.rows += 1
        if self.rows % 50 == 0:
            self.file.flush()

    def close(self):
        if not self.file.closed:
            self.file.close()
            self.get_logger().info(f"Zapisano {self.rows} redaka u {self.csv_path}")


def main_flight_logger(args=None):
    rclpy.init(args=args)
    node = FlightLogger()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()





# ============================================================================
# POKRETANJE ČVORA PO IMENU
# ============================================================================

NODES = {
    "show_conductor": main_show_conductor,
    "swarm_controller": main_swarm_controller,
    "gazebo_leds": main_gazebo_leds,
    "led_visualizer": main_led_visualizer,
    "flight_logger": main_flight_logger,
}


def main():
    """Pokreće čvor čije je ime prvi argument naredbenog retka."""
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name not in NODES:
        print("Upotreba: python3 drone_show_ros2_cvorovi.py <čvor> [--ros-args ...]")
        print("Čvorovi: " + ", ".join(NODES))
        sys.exit(1)
    NODES[name]()


if __name__ == "__main__":
    main()
