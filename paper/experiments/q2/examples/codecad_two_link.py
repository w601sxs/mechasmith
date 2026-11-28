"""Example for the code-CAD condition: a base and one arm on a hinge, modelled with build123d,
exported as STL meshes, and written into a MuJoCo MJCF model. Positions are in millimetres in
the CAD; the MJCF is in metres, so meshes are scaled by 0.001.

Run: python two_link.py   -> meshes/*.stl and robot.xml
"""
from pathlib import Path

from build123d import Box, Cylinder, Pos, Rot, export_stl

out = Path("meshes")
out.mkdir(exist_ok=True)

# Base: a 60 x 60 x 20 mm block with a fork of two cheeks; the hinge axis is +y at z = 60 mm and
# passes through both cheeks (a pin through bored holes, which the model leaves out).
base = Pos(0, 0, 10) * Box(60, 60, 20)
for y in (-10, 10):
    base += Pos(0, y, 45) * Box(16, 4, 50)
# Arm: a 120 mm bar from the hinge along +x with a round boss on the axis, drawn in its own body
# frame (origin on the hinge axis). It is 14 mm wide, so it clears the cheeks by 1 mm a side.
arm = Pos(60, 0, 0) * Box(120, 14, 10) + Rot(90, 0, 0) * Cylinder(9, 14)
export_stl(base, str(out / "base.stl"))
export_stl(arm, str(out / "arm.stl"))

Path("robot.xml").write_text("""<mujoco model="two_link">
  <compiler angle="radian"/>
  <asset>
    <mesh name="base" file="meshes/base.stl" scale="0.001 0.001 0.001"/>
    <mesh name="arm" file="meshes/arm.stl" scale="0.001 0.001 0.001"/>
  </asset>
  <worldbody>
    <body name="base">
      <geom type="mesh" mesh="base" density="1240"/>
      <body name="arm" pos="0 0 0.06">
        <joint name="shoulder" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
        <geom type="mesh" mesh="arm" density="1240"/>
        <site name="tip" pos="0.12 0 0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="shoulder" joint="shoulder" kp="20" forcerange="-1 1"/>
  </actuator>
</mujoco>
""")
