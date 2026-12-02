# Third-party
import numpy as np
import pytest
import scipy.spatial

# First-party
from neural_lam.graphs import graph_utils as gutils
from neural_lam.graphs.icosahedral_mesh import TriangularMesh


def _local_mesh_and_grid(edge_length, seed=0):
    """
    Triangular mesh patch on the unit sphere with edges of about
    `edge_length`, random grid points inside it, and the index of the face
    containing each grid point.

    The patch is built in the gnomonic projection around a point, which maps
    great circles to straight lines: a point lies in a (chord) triangle,
    projected radially, exactly when its gnomonic projection lies in the
    projected triangle.
    """
    rng = np.random.default_rng(seed)
    centre = gutils.node_lat_lon_to_cart(np.array([[303.0, 13.0]]))[0]
    e1 = np.cross([0.0, 0.0, 1.0], centre)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(centre, e1)

    # jittered lattice in the gnomonic plane, 20 x 20 nodes
    n = 20
    uv = (
        np.stack(np.meshgrid(np.arange(n), np.arange(n)), axis=-1).reshape(
            -1, 2
        )
        * edge_length
    )
    uv += rng.uniform(-0.2, 0.2, uv.shape) * edge_length
    delaunay = scipy.spatial.Delaunay(uv)

    def to_sphere(uv):
        xyz = centre + uv[:, :1] * e1 + uv[:, 1:] * e2
        return xyz / np.linalg.norm(xyz, axis=1, keepdims=True)

    mesh = TriangularMesh(
        vertices=to_sphere(uv), faces=delaunay.simplices.astype(np.int64)
    )

    grid_uv = rng.uniform(edge_length, (n - 2) * edge_length, (500, 2))
    containing_face = delaunay.find_simplex(grid_uv)
    assert np.all(containing_face >= 0)
    grid_lat_lon = gutils.node_cart_to_lat_lon(to_sphere(grid_uv))
    return mesh, grid_lat_lon, containing_face


@pytest.mark.parametrize(
    "edge_length",
    # ~64 km, ~6.4 km and ~0.64 km on the Earth (13 splits: ~1e-4)
    [1e-2, 1e-3, 1e-4],
)
def test_in_mesh_triangle_indices_irregular_finds_containing_face(
    edge_length,
):
    mesh, grid_lat_lon, containing_face = _local_mesh_and_grid(edge_length)

    grid_indices, mesh_indices = gutils.in_mesh_triangle_indices_irregular(
        grid_lat_lon=grid_lat_lon, mesh=mesh
    )

    num_grid = len(grid_lat_lon)
    np.testing.assert_array_equal(
        grid_indices, np.repeat(np.arange(num_grid), 3)
    )
    found = np.sort(mesh_indices.reshape(num_grid, 3), axis=1)
    expected = np.sort(mesh.faces[containing_face], axis=1)
    num_wrong = int(np.any(found != expected, axis=1).sum())
    assert num_wrong == 0, f"{num_wrong}/{num_grid} grid points in wrong face"
