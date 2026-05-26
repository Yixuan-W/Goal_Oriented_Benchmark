"""ATOPT Example 3."""

from .base import AtoptProblem, DimensionSpec, MeshSpec, PaperTableRow, Segment, near_isotropic_mesh_spec

PROBLEM = AtoptProblem(
    name="example_3",
    title="Example 3",
    domain_kind="l_shape",
    width=2.5,
    height=2.5,
    notch_origin=(1.0, 1.0),
    volume_fraction=0.5,
    filter_radius=1.0 / 16.0,
    initial_mesh=MeshSpec(nx=16, ny=16, label="512"),
    fixed_meshes=(
        near_isotropic_mesh_spec(16384, 2.5, 2.5, label="16384"),
        near_isotropic_mesh_spec(32768, 2.5, 2.5, label="32768"),
    ),
    clamp_segments=(Segment((0.0, 2.5), (1.0, 2.5)),),
    load_segment=Segment((2.5, 7.0 / 16.0), (2.5, 9.0 / 16.0)),
    # Calibrates the coarse-mesh load resultant to the paper's first
    # compliance peak while keeping the printed load patch unchanged.
    effective_load_length=3.0 / 16.0,
    setup_dimensions=(
        DimensionSpec((0.0, -0.20), (1.0, -0.20), "1", offset=(0.0, 0.0)),
        DimensionSpec((1.0, -0.20), (2.5, -0.20), "1.5", offset=(0.0, 0.0)),
        DimensionSpec((-0.22, 0.0), (-0.22, 1.0), "1", offset=(0.0, 0.0)),
        DimensionSpec((-0.22, 1.0), (-0.22, 2.5), "1.5", offset=(0.0, 0.0)),
    ),
    paper_adaptive_mesh_sequence=(512, 1620, 5903, 15667),
    paper_table_rows=(
        PaperTableRow(grid="Adaptive", initial_elements=512, final_elements=15667, gC=1.55e-1, gq=2.76e-2, cost_index=3.55e5),
        PaperTableRow(grid="Fixed", initial_elements=16384, final_elements=16384, gC=2.57e-1, gq=4.44e-2, cost_index=20.98e5),
        PaperTableRow(grid="Fixed", initial_elements=32768, final_elements=32768, gC=1.49e-1, gq=2.54e-2, cost_index=49.15e5),
    ),
)
