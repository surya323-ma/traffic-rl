"""Builds the SUMO network (4-way, 1 lane per approach) and route files."""
import subprocess
from .config import SUMO_DIR, ARMS, OPPOSITE, SEG, SIM_SECONDS, sumo_binary

COORD = {"N": (0, 300), "S": (0, -300), "E": (300, 0), "W": (-300, 0)}


def ensure_network():
    net = SUMO_DIR / "net.net.xml"
    if net.exists():
        return net
    SUMO_DIR.mkdir(exist_ok=True)
    nodes = ['<nodes>', '<node id="C" x="0" y="0" type="traffic_light"/>']
    nodes += [f'<node id="{a}" x="{x}" y="{y}" type="dead_end"/>' for a, (x, y) in COORD.items()]
    edges = ['<edges>']
    for a in ARMS:
        edges.append(f'<edge id="{a}2C" from="{a}" to="C" numLanes="1" speed="13.89"/>')
        edges.append(f'<edge id="C2{a}" from="C" to="{a}" numLanes="1" speed="13.89"/>')
    (SUMO_DIR / "nodes.nod.xml").write_text("\n".join(nodes + ['</nodes>']))
    (SUMO_DIR / "edges.edg.xml").write_text("\n".join(edges + ['</edges>']))
    subprocess.run([sumo_binary("netconvert"), "-n", str(SUMO_DIR / "nodes.nod.xml"),
                    "-e", str(SUMO_DIR / "edges.edg.xml"), "-o", str(net),
                    "--no-turnarounds", "true", "--tls.default-type", "static"],
                   check=True, capture_output=True)
    return net


def write_routes(path, prof):
    """Straight-through traffic from every arm. Flow ids start with the arm letter."""
    L = ['<routes>', '<vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5" minGap="2.5" maxSpeed="13.89"/>']
    for a in ARMS:
        L.append(f'<route id="r{a}" edges="{a}2C C2{OPPOSITE[a]}"/>')
    for seg in range(SIM_SECONDS // SEG):
        for i, a in enumerate(ARMS):
            p = prof[seg, i] / 3600.0
            if p > 0:
                L.append(f'<flow id="{a}_{seg}" type="car" route="r{a}" begin="{seg*SEG}" end="{(seg+1)*SEG}" '
                         f'probability="{p:.5f}" departLane="best" departSpeed="max"/>')
    L.append('</routes>')
    with open(path, "w") as f:
        f.write("\n".join(L))
