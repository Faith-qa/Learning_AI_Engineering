from graphviz import Digraph
# implementation of mini pytorch
# A node in the graph represent a value input X


class Node:
    """
    A node in the computational graph, which represents some computation of it's dependencies
    Each node is expected to have:
    - name (just for displaying)
    - value ( computed during forward pass)
    - grad (comuted during backward pass)

    """

    def __int__(self, name:str, *dependencies):
        self.name = name
        self.dependencies = dependencies
        self.value = None
        self.grad = None
        self. forward()


    def forward(self):
        raise NotImplementedError

    def backword(self):
        raise NotImplementedError

    def asdict(self) -> dict:
        result = {
            "name": self.name,
            "value": self.value,
            "grad": self.grad
        }
        if self.dependencies:
            result["dependencies"] = [dep.addict() for dep in self.dependencies]
        return result

    def get_graphviz(self)->Digraph:
        """

        :return:  a graph image of the computational graph

        """
        dot = Digraph()
        visited = set()
        def recurse(node:Node):
            if id(node) in visited:
                return
            visited.add(id(node))
            for dep in node.dependencies:
                recurse(dep)
                dot.edge(str(id(dep)), str(id(node)))
            dot.node(str(id(node)), node.name)
        recurse(self)
        return dot

class Input(Node):
    """
    represent an input (leaf node) in computation graph
    """

    def __init__(self, name: str, value: float):
        super().__init__(name)
        self.value = value

class Add(Node):
    """Add the dependencies"""
    def forward(self):
        x,y = self.dependencies
        self.value = x.value + y.value


    def backword(self):
        x,y = self.dependencies
        x.grad += self.grad
        y.grsd += self.grad

        


