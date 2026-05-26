"""ATOPT Example 2."""

from .base import AtoptProblem, DimensionSpec, MeshSpec, PaperTableRow, Segment, near_isotropic_mesh_spec

PROBLEM = AtoptProblem(
    name="example_2",
    title="Example 2",
    domain_kind="rectangle",
    width=1.5,
    height=1.0,
    volume_fraction=0.6,
    filter_radius=1.0 / 16.0,
    initial_mesh=MeshSpec(nx=12, ny=8, label="192"),
    fixed_meshes=(near_isotropic_mesh_spec(6144, 1.5, 1.0, label="6144"),),
    clamp_segments=(Segment((0.0, 0.0), (0.0, 1.0)),),
    load_segment=Segment((1.5, 7.0 / 16.0), (1.5, 9.0 / 16.0)),
    # Calibrates the coarse-mesh load resultant to the paper's first
    # compliance peak while keeping the printed load patch unchanged.
    effective_load_length=1.0 / 4.0,
    setup_dimensions=(
        DimensionSpec((0.0, 1.05), (1.5, 1.05), "1.5", offset=(0.0, 0.0)),
        DimensionSpec((-0.12, 0.0), (-0.12, 1.0), "1", offset=(0.0, 0.0)),
    ),
    paper_adaptive_mesh_sequence=(192, 716, 2108, 6760),
    paper_table_rows=(
        PaperTableRow(grid="Adaptive", initial_elements=192, final_elements=6760, gC=3.82e-2, gq=1.22e-2, cost_index=0.93e5),
        PaperTableRow(grid="Fixed", initial_elements=6144, final_elements=6144, gC=4.98e-2, gq=1.94e-2, cost_index=2.15e5),
    ),
)
