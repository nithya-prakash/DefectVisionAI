from setuptools import setup

package_name = "defect_vision_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", ["launch/inspection.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="nithya-prakash",
    description="Runs the DefectVisionAI detector as a ROS 2 node.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "inspector = defect_vision_ros.inspector_node:main",
            "camera_sim = defect_vision_ros.camera_sim_node:main",
            "replay_check = defect_vision_ros.replay_check:main",
        ],
    },
)
