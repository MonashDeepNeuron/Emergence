#!/usr/bin/env python3
"""Turn the raw SolidWorks export (urdf/original/) into urdf/rover.urdf.xacro.

Re-run after re-exporting from SolidWorks:
    python3 urdf/fix_solidworks_urdf.py urdf/original/rover_solidworks_export.urdf urdf/rover.urdf.xacro

Fixes applied (the export's numbers are otherwise kept as-is):
  * mesh URIs -> package://rover_description/meshes/...   (export used an invalid package name)
  * joints renamed <name>_joint                      (SDF forbids a joint and link sharing a name)
  * zero limits replaced: wheels free-spinning, rockers/bogies passive with real ranges
  * rocker_to_rocker_* made fixed                    (rear wheel arm is rigid on a rocker-bogie)
  * rocker_right mimics rocker_left (multiplier -1)  (stands in for the differential bar)
  * all wheel axes +y                                (so +velocity drives forward on both sides)
  * br_wheel frame moved to the wheel centre         (export left it ~35 cm away)
  * wheel collisions -> cylinders, camera/LiDAR collisions -> boxes
  * named materials, robot renamed 'rover', massless base_footprint root link
"""
import sys
import xml.etree.ElementTree as ET

WHEELS = ['fl_wheel', 'ml_wheel', 'bl_wheel', 'fr_wheel', 'mr_wheel', 'br_wheel']
WHEEL_RADIUS = 0.053
WHEEL_WIDTH = 0.05

src, dst = sys.argv[1], sys.argv[2]
robot = ET.parse(src).getroot()
robot.set('name', 'rover')
robot.set('xmlns:xacro', 'http://ros.org/wiki/xacro')


def vec(s):
    return [float(v) for v in s.split()]


def fmt(v):
    return ' '.join(f'{x:.9g}' for x in v)


links = {l.get('name'): l for l in robot.findall('link')}
joints = {j.get('name'): j for j in robot.findall('joint')}

# --- br_wheel: move its frame onto the wheel's centre ------------------------
# mesh bbox centre in its own frame is (-0.3269, -0.0704, -0.1065); others are (0, ±0.041, 0)
shift = [-0.3268959, 0.0, -0.1065029]
bj = joints['br_wheel'].find('origin')
bj.set('xyz', fmt([a + b for a, b in zip(vec(bj.get('xyz')), shift)]))
for tag in ('visual', 'collision', 'inertial'):
    o = links['br_wheel'].find(tag).find('origin')
    o.set('xyz', fmt([a - b for a, b in zip(vec(o.get('xyz')), shift)]))

# --- materials and mesh paths ------------------------------------------------
for link in robot.findall('link'):
    for mat in link.iter('material'):
        rgba = mat.find('color').get('rgba')
        mat.set('name', 'dark' if rgba.startswith('0.10') else 'white')
    for mesh in link.iter('mesh'):
        fn = mesh.get('filename').rsplit('/', 1)[-1]
        mesh.set('filename', f'package://rover_description/meshes/{fn}')

# --- collisions --------------------------------------------------------------
for name in WHEELS:
    col = links[name].find('collision')
    # tread centre in the wheel frame (from the mesh bounding boxes)
    tread_y = -0.0704 if name == 'br_wheel' else (0.0413 if name[1] == 'r' else -0.0413)
    col.find('origin').set('xyz', fmt([0, tread_y, 0]))
    col.find('origin').set('rpy', '1.5707963 0 0')
    geom = col.find('geometry')
    geom.clear()
    ET.SubElement(geom, 'cylinder', radius=str(WHEEL_RADIUS), length=str(WHEEL_WIDTH))

for name, centre, size in [('LiDAR', '-0.0022 0 -0.0773', '0.0657 0.1106 0.2405'),
                           ('camera', '0.0053 0 -0.0535', '0.0478 0.0910 0.1481')]:
    col = links[name].find('collision')
    col.find('origin').set('xyz', centre)
    geom = col.find('geometry')
    geom.clear()
    ET.SubElement(geom, 'box', size=size)

# --- joints ------------------------------------------------------------------
def set_limit(j, lower=None, upper=None, effort='10', velocity='20'):
    lim = j.find('limit')
    if lim is None:
        lim = ET.SubElement(j, 'limit')
    lim.attrib.clear()
    if lower is not None:
        lim.set('lower', lower)
        lim.set('upper', upper)
    lim.set('effort', effort)
    lim.set('velocity', velocity)


def add_dynamics(j, damping):
    ET.SubElement(j, 'dynamics', damping=damping, friction='0')


for name, j in joints.items():
    if name in WHEELS:
        j.find('axis').set('xyz', '0 1 0')
        set_limit(j)
    elif name in ('rocker_left', 'rocker_right'):
        set_limit(j, '-0.5', '0.5', '100', '5')
        add_dynamics(j, '0.5')
    elif name.startswith('rocker_to_bogie'):
        set_limit(j, '-0.6', '0.6', '100', '5')
        add_dynamics(j, '0.2')
    elif name.startswith('rocker_to_rocker'):
        j.set('type', 'fixed')
        for tag in ('axis', 'limit'):
            if j.find(tag) is not None:
                j.remove(j.find(tag))
    if j.get('type') == 'fixed' and j.find('axis') is not None:
        j.remove(j.find('axis'))
    if not name.endswith('_joint'):
        j.set('name', name + '_joint')

ET.SubElement(joints['rocker_right'], 'mimic', joint='rocker_left_joint', multiplier='-1', offset='0')

# --- massless root link (KDL / robot_state_publisher can't use a root link with inertia) ---
fp = ET.Element('link', name='base_footprint')
fj = ET.Element('joint', name='base_footprint_joint', type='fixed')
ET.SubElement(fj, 'parent', link='base_footprint')
ET.SubElement(fj, 'child', link='base_link')
robot.insert(0, fj)
robot.insert(0, fp)

# --- write -------------------------------------------------------------------
ET.indent(robot, '  ')
body = ET.tostring(robot, encoding='unicode')
header = ('<?xml version="1.0"?>\n'
          '<!-- GENERATED by urdf/fix_solidworks_urdf.py from urdf/original/rover_solidworks_export.urdf.\n'
          '     Edit the script, not this file. Simulator-only extras live in rover_gazebo. -->\n')
open(dst, 'w').write(header + body + '\n')
print('wrote', dst)
