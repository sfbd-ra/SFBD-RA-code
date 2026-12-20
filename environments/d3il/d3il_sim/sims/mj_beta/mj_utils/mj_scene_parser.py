import xml.etree.ElementTree as Et
from itertools import chain
from xml.etree.ElementTree import Element

import mujoco

from environments.d3il.d3il_sim.sims.mj_beta.mj_utils.mj_helper import IncludeType
from environments.d3il.d3il_sim.sims.mj_beta.mj_utils.mj_scene_object import MjSurrounding
from environments.d3il.d3il_sim.sims.mj_beta.MjLoadable import MjLoadable, MjIncludeTemplate
from environments.d3il.d3il_sim.utils.sim_path import d3il_path


class MjSceneParser:
    """
    Class for parsing assets to the xml file for setting up the scene for a mujoco environment.
    New created assets are written at the end of the worldbody element which specifies the assets in the environment.
    """

    def __init__(self, main_xml_path=None):
        if main_xml_path is None:
            main_xml_path = "./models/mj/surroundings/base.xml"

        with open(d3il_path(main_xml_path), "r") as file:
            self.scene_xml = file.read()

        # file and assets collections
        self.assets = {}
        self.mj_xml_string = ""

        # Read File
        self._tree = Et.ElementTree(Et.fromstring(self.scene_xml))
        self._root = self._tree.getroot()
        self._worldbody = self._root.find("worldbody")
        assert self._worldbody, "Error, xml file does contain a world body."

    def create_scene(self, mj_robots, mj_surrounding, object_list: list, dt):
        if object_list is None:
            object_list = []
        if not isinstance(object_list, list):
            object_list = [object_list]

        all_objects = chain([mj_surrounding], object_list, mj_robots)

        for obj in all_objects:
            self.load_mj_loadable(obj)

        self.set_dt(dt)


        model = mujoco.MjModel.from_xml_string(self.mj_xml_string, self.assets)
        data = mujoco.MjData(model)

        self.cleanup(all_objects)
        return model, data

    # def save_final_xml(self, output_path="final_scene.xml"):
    #     """
    #     Save the complete assembled XML to a file
        
    #     Args:
    #         output_path: Where to save the XML file
    #     """
    #     import os
    #     from pathlib import Path
        
    #     # Save main XML
    #     output_dir = Path(output_path).parent
    #     output_dir.mkdir(parents=True, exist_ok=True)
        
    #     with open(output_path, 'w') as f:
    #         f.write(self.mj_xml_string)
        
    #     print(f"Final XML saved to: {output_path}")
        
    #     # Save assets (meshes, textures) if any
    #     if self.assets:
    #         assets_dir = output_dir / "assets"
    #         assets_dir.mkdir(exist_ok=True)
            
    #         for asset_name, asset_data in self.assets.items():
    #             asset_path = assets_dir / asset_name
    #             asset_path.parent.mkdir(parents=True, exist_ok=True)
                
    #             if isinstance(asset_data, bytes):
    #                 with open(asset_path, 'wb') as f:
    #                     f.write(asset_data)
    #             else:
    #                 with open(asset_path, 'w') as f:
    #                     f.write(asset_data)
            
    #         print(f"{len(self.assets)} assets saved to: {assets_dir}")
        
    #     return output_path

    def save_final_xml(self, output_path="final_scene.xml"):
        """
        Save the complete assembled XML to a file with all includes inlined
        
        Args:
            output_path: Where to save the XML file
        """
        import os
        import shutil
        from pathlib import Path
        import mujoco
        import xml.etree.ElementTree as Et
        
        # Save main XML
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        meshes_dir = output_dir / "meshes"
        meshes_dir.mkdir(exist_ok=True)
        
        # Use MuJoCo to compile and save the flattened XML
        try:
            # Compile the model from our XML string
            model = mujoco.MjModel.from_xml_string(self.mj_xml_string, self.assets)
            
            # Save the flattened XML (all includes expanded)
            mujoco.mj_saveLastXML(output_path, model)
            
            # Post-process: Add meshdir to compiler and update mesh paths
            tree = Et.parse(output_path)
            root = tree.getroot()
            
            # Add meshdir to compiler tag
            compiler = root.find('compiler')
            if compiler is not None:
                compiler.set('meshdir', 'meshes')
            else:
                compiler = Et.SubElement(root, 'compiler', attrib={'meshdir': 'meshes'})
                root.insert(0, compiler)  # Insert at beginning
            
            # Update all mesh file paths to be relative to meshdir
            for mesh in root.findall('.//mesh'):
                if 'file' in mesh.attrib:
                    mesh_file = Path(mesh.attrib['file']).name  # Just filename
                    mesh.attrib['file'] = mesh_file
            
            # Save modified XML
            tree.write(output_path, encoding='unicode', xml_declaration=True)
            
            print(f"Standalone XML saved to: {output_path}")
            print(f"   (Meshes will be loaded from 'meshes/' subdirectory)")
            
        except Exception as e:
            # Fallback: save the raw XML string
            print(f"WARNING:  Could not flatten XML, saving raw version: {e}")
            with open(output_path, 'w') as f:
                f.write(self.mj_xml_string)
            print(f"Raw XML saved to: {output_path}")
        
        # Save mesh files to meshes/ subdirectory
        if self.assets:
            mesh_count = 0
            for asset_name, asset_data in self.assets.items():
                asset_path = meshes_dir / asset_name
                asset_path.parent.mkdir(parents=True, exist_ok=True)
                
                if isinstance(asset_data, bytes):
                    with open(asset_path, 'wb') as f:
                        f.write(asset_data)
                    mesh_count += 1
                else:
                    with open(asset_path, 'w') as f:
                        f.write(asset_data)
                    mesh_count += 1
            
            print(f"{mesh_count} mesh files saved to: {meshes_dir}")
        
        # Also copy original mesh files from models directory
        mesh_source_dir = Path(d3il_path("./models/mj/robot/meshes/panda/"))
        if mesh_source_dir.exists():
            for mesh_file in mesh_source_dir.glob("*.stl"):
                dest = meshes_dir / mesh_file.name
                if not dest.exists():
                    shutil.copy(mesh_file, dest)
                    print(f"   Copied: {mesh_file.name}")
        
        return output_path

    def load_mj_loadable(self, mj_loadable: MjLoadable):
        """
        loads MujocoLoadable objects to the Scene XML
        Args:
            mj_loadable: a MujocoLoadable Implementation

        Returns:
            None
        """
        if hasattr(mj_loadable, "mj_load") and callable(mj_loadable.mj_load):
            xml_element, assets, include_type = mj_loadable.mj_load()
        else:
            from environments.d3il.d3il_sim.sims.mj_beta.MjFactory import MjFactory
            loader = MjFactory().prim_loading()
            xml_element, assets, include_type = loader(mj_loadable)
            
        if include_type == IncludeType.FILE_INCLUDE:
            self._root.append(xml_element)  # append Include instruction
        elif include_type == IncludeType.WORLD_BODY:
            self._worldbody.append(
                xml_element
            )  # append the new object to the worldbody of the XML file
        elif include_type == IncludeType.MJ_INCLUDE:
            for child in xml_element:
                self._root.append(child)
        elif include_type == IncludeType.VIRTUAL_INCLUDE:
            return
        else:
            raise ValueError("Unknown IncludeType")

        self.indent(self._root)  # ensures correct indentation

        # write everything to string and append assets
        self.mj_xml_string = Et.tostring(self._root, encoding="unicode", method="xml")
        self.assets.update(assets)

    def set_dt(self, dt=0.001):
        """
        Sets 1 / number of timesteps mujoco needs for executing one second of wall-clock time by writing to the root
        xml.file.

        Args:
            dt:
                1 / number of timesteps needed for computing one second of wall-clock time

        Returns:
            No return value

        """
        options = self._root.find("option")
        options.set("timestep", str(dt))
        self.indent(self._root)  # ensures correct indentation
        self.mj_xml_string = Et.tostring(self._root, encoding="unicode", method="xml")

    def indent(self, elem: Element, level=0):
        """
        Helper function:
        Ensures that the element which is written to the xml file is correctly indented.

        Returns:
            No return value
        """
        i = "\n" + level * "  "
        if len(elem):
            if not elem.text or not elem.text.strip():
                elem.text = i + "  "
            if not elem.tail or not elem.tail.strip():
                elem.tail = i
            for elem in elem:
                self.indent(elem, level + 1)
            if not elem.tail or not elem.tail.strip():
                elem.tail = i
        else:
            if level and (not elem.tail or not elem.tail.strip()):
                elem.tail = i

    def cleanup(self, objects: list):
        for obj in objects:
            if isinstance(obj, MjIncludeTemplate):
                obj.cleanup()