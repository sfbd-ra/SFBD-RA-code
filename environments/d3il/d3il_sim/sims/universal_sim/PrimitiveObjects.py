from enum import Enum
from typing import List, Tuple

from environments.d3il.d3il_sim.core.sim_object.sim_object import SimObject


class PrimitiveObject(SimObject):
    class Shape(Enum):
        BOX = "box"
        SPHERE = "sphere"
        CYLINDER = "cylinder"

    def __init__(
        self,
        name: str,
        init_pos,
        init_quat,
        mass: float,
        size,
        rgba,
        static: bool,
        visual_only: bool,
        obj_type: Shape,
        solimp: List[float] = None,
        solref: List[float] = None,
    ):
        super(PrimitiveObject, self).__init__(name, init_pos, init_quat)
        self.type = obj_type
        self.mass = mass
        self.size = size
        self.static = static
        self.visual_only = visual_only

        if rgba is None:
            rgba = [0.5, 0.5, 0.5, 1.0]
        self.rgba = rgba

        self.solimp = solimp
        self.solref = solref

    def get_poi(self) -> list:
        return [self.name]

    # PrimitiveObject Loading function is registered by each Simulators Factory!


class Box(PrimitiveObject):
    def __init__(
        self,
        name: str,
        init_pos,
        init_quat,
        mass: float = 0.1,
        size=None,
        rgba=None,
        static: bool = False,
        visual_only: bool = False,
        solimp: List[float] = None,
        solref: List[float] = None,
    ):
        if size is None:
            size = [0.02, 0.02, 0.02]

        if len(size) != 3:
            raise ValueError("Expected list of size three for size attribute.")
        super(Box, self).__init__(
            name,
            init_pos,
            init_quat,
            mass,
            size,
            rgba,
            static,
            visual_only,
            self.Shape.BOX,
            solimp,
            solref,
        )
    # def mj_load(self):
    #     """
    #     Minimal MuJoCo loader for Box.
    #     Returns:
    #         xml_element: An XML element representing the box (minimal stub)
    #         assets: dict (empty for now)
    #         include_type: Enum value (choose WORLD_BODY as default)
    #     """
    #     from xml.etree.ElementTree import Element
    #     # Create a minimal body element for MuJoCo
    #     body = Element("body", name=self.name)
    #     geom = Element(
    #         "geom",
    #         type="box",
    #         size="{} {} {}".format(*self.size),
    #         pos="{} {} {}".format(*self.init_pos),
    #         quat="{} {} {} {}".format(*self.init_quat),
    #         mass=str(self.mass),
    #         rgba="{} {} {} {}".format(*(self.rgba if self.rgba else [1, 0, 0, 1])),
    #     )
    #     body.append(geom)
    #     assets = {}
    #     # Import the correct IncludeType enum
    #     from environments.d3il.d3il_sim.sims.mj_beta.mj_utils.mj_helper import IncludeType
    #     include_type = IncludeType.WORLD_BODY
    #     return body, assets, include_type

    # def mj_load(self):
    #     from xml.etree.ElementTree import Element
    #     # Create a minimal body element for MuJoCo
    #     body = Element("body", 
    #             name=self.name, 
    #             pos="{} {} {}".format(*self.init_pos),
    #             quat="{} {} {} {}".format(*self.init_quat))
    #     geom = Element(
    #         "geom",
    #         type="box",
    #         size="{} {} {}".format(*self.size),
    #         contype="1",
    #         conaffinity="1",
    #         # mass=str(self.mass),
    #         density="1000",
    #         rgba="{} {} {} {}".format(*(self.rgba if self.rgba else [1, 0, 0, 1])),
    #     )
    #     body.append(geom)
    #     assets = {}
    #     # Import the correct IncludeType enum
    #     from environments.d3il.d3il_sim.sims.mj_beta.mj_utils.mj_helper import IncludeType
    #     include_type = IncludeType.WORLD_BODY
    #     return body, assets, include_type
    
class Sphere(PrimitiveObject):
    def __init__(
        self,
        name: str,
        init_pos,
        init_quat,
        mass: float = 0.1,
        size=None,
        rgba=None,
        static: bool = False,
        visual_only: bool = False,
        solimp: List[float] = None,
        solref: List[float] = None,
    ):
        if size is None:
            size = [0.02]

        if len(size) != 1:
            raise ValueError("Expected list of size one for size attribute")
        super(Sphere, self).__init__(
            name,
            init_pos,
            init_quat,
            mass,
            size,
            rgba,
            static,
            visual_only,
            self.Shape.SPHERE,
            solimp,
            solref,
        )


class Cylinder(PrimitiveObject):
    def __init__(
        self,
        name: str,
        init_pos,
        init_quat,
        mass: float = 0.1,
        size=None,
        rgba=None,
        static: bool = False,
        visual_only: bool = False,
        solimp: List[float] = None,
        solref: List[float] = None,
    ):
        if size is None:
            size = [0.02, 0.02]

        if len(size) != 2:
            raise ValueError("Expected list of size two for size attribute.")
        super(Cylinder, self).__init__(
            name,
            init_pos,
            init_quat,
            mass,
            size,
            rgba,
            static,
            visual_only,
            self.Shape.CYLINDER,
            solimp,
            solref,
        )
