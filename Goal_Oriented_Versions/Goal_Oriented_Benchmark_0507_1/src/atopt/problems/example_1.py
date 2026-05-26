"""ATOPT Example 1."""

from .base import AtoptProblem, DimensionSpec, MeshSpec, PaperTableRow, Segment, near_isotropic_mesh_spec

PROBLEM = AtoptProblem(
    name="example_1",
    title="Example 1",
    domain_kind="rectangle",
    width=1.0,
    height=1.0,
    volume_fraction=0.6,
    filter_radius=1.0 / 16.0,
    initial_mesh=MeshSpec(nx=8, ny=8, label="128"),
    fixed_meshes=(near_isotropic_mesh_spec(4096, 1.0, 1.0, label="4096"),),
    clamp_segments=(Segment((0.0, 0.0), (0.0, 1.0)),),
    load_segment=Segment((1.0, 0.0), (1.0, 1.0 / 8.0)),
    setup_dimensions=(
        DimensionSpec((0.0, 1.05), (1.0, 1.05), "1", offset=(0.0, 0.0)),
        DimensionSpec((-0.10, 0.0), (-0.10, 1.0), "1", offset=(0.0, 0.0)),
    ),
    paper_adaptive_mesh_sequence=(128, 438, 1722, 4880),
    paper_table_rows=(
        PaperTableRow(grid="Adaptive", initial_elements=128, final_elements=4880, gC=4.50e-3, gq=6.40e-3, cost_index=1.23e5),
        PaperTableRow(grid="Fixed", initial_elements=4096, final_elements=4096, gC=8.36e-3, gq=12.13e-3, cost_index=2.50e5),
    ),
)
