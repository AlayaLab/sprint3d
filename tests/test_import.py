import importlib

import pytest


@pytest.mark.parametrize("name", [
    "sprint3d", "sprint3d.config", "sprint3d.levers", "sprint3d.weights",
    "sprint3d.students.lora", "sprint3d.students.fold", "sprint3d.students.load",
    "sprint3d.mesh.uv_atlas", "sprint3d.mesh.remesh", "sprint3d.mesh.simplify", "sprint3d.mesh.bvh",
    "sprint3d.mesh.tiled_path", "sprint3d.export.glb", "sprint3d.runtime.timing",
    "sprint3d.runtime.streams", "sprint3d.runtime.attention", "sprint3d.stages.shape",
    "sprint3d.stages.structure",
])
def test_import(name):
    importlib.import_module(name)


def test_lazy_pipeline_attribute():
    import sprint3d

    assert "Sprint3D" in sprint3d.__all__


def test_tiled_path_names_its_legacy_builds():
    from sprint3d.mesh import tiled_path

    assert set(tiled_path.HOST_BVH_MODULES) == {"openmp", "openmp_nogil", "openmp_pinned"}
    assert tiled_path.XATLAS_SINGLE_MODULE == "sprint3d_xatlas_single"
