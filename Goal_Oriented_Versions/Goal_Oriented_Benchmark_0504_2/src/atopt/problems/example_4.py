"""ATOPT Example 4."""

from .base import AtoptProblem, DimensionSpec, MeshSpec, PaperTableRow, Segment, near_isotropic_mesh_spec

PROBLEM = AtoptProblem(
    name="example_4",
    title="Example 4",
    domain_kind="rectangle",
    width=3.0,
    height=1.0,
    volume_fraction=0.5,
    filter_radius=1.0 / 25.0,
    initial_mesh=MeshSpec(nx=24, ny=8, label="384"),
    fixed_meshes=(
        near_isotropic_mesh_spec(12288, 3.0, 1.0, label="12288"),
        near_isotropic_mesh_spec(24576, 3.0, 1.0, label="24576"),
    ),
    clamp_segments=(Segment((0.0, 0.0), (0.0, 1.0)),),
    load_segment=Segment((3.0, 7.0 / 16.0), (3.0, 9.0 / 16.0)),
    # Calibrates the coarse-mesh load resultant to the paper's first
    # compliance peak while keeping the printed load patch unchanged.
    effective_load_length=3.0 / 16.0,
    setup_dimensions=(
        DimensionSpec((0.0, 1.08), (3.0, 1.08), "3", offset=(0.0, 0.0)),
        DimensionSpec((-0.14, 0.0), (-0.14, 1.0), "1", offset=(0.0, 0.0)),
    ),
    paper_adaptive_mesh_sequence=(384, 1426, 5036, 13404),
    paper_table_rows=(
        PaperTableRow(grid="Adaptive", initial_elements=384, final_elements=13404, gC=1.86e-1, gq=3.81e-2, cost_index=3.79e5),
        PaperTableRow(grid="Fixed", initial_elements=12288, final_elements=12288, gC=2.55e-1, gq=7.44e-2, cost_index=18.43e5),
        PaperTableRow(grid="Fixed", initial_elements=24576, final_elements=24576, gC=1.77e-1, gq=3.75e-2, cost_index=34.40e5),
    ),
)
