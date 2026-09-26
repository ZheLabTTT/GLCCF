import os
from pathlib import Path
import xml.etree.ElementTree as ET

import networkx as nx


def load_topology(xml_path=None, num_nodes=None):
    path = Path(xml_path or os.environ.get('GLCCF_LINKS_PATH', Path(__file__).parent / 'data' / 'links.xml'))
    if not path.is_file():
        raise FileNotFoundError(f'Provide a zero-based topology XML at {path} or set GLCCF_LINKS_PATH')
    graph = nx.Graph()
    root = ET.parse(path).getroot()
    ids = {int(link.get(key)) for link in root.iter('link') for key in ('left', 'right')}
    ids.update(int(node.get('id')) for node in root.iter('node'))
    if num_nodes is None:
        num_nodes = max(ids, default=-1) + 1
    if num_nodes < 1 or ids != set(range(num_nodes)):
        raise ValueError('Declare all zero-based nodes, including isolated nodes')
    graph.add_nodes_from(range(num_nodes))
    for link in root.iter('link'):
        source = int(link.get('left'))
        target = int(link.get('right'))
        if not (0 <= source < num_nodes and 0 <= target < num_nodes):
            raise ValueError('Topology IDs must match zero-based state row indices')
        weight = float(link.get('delay', '1'))
        if not 0 <= weight < float('inf'):
            raise ValueError('Link delay must be finite and nonnegative')
        graph.add_edge(source, target, weight=weight)
    return graph
