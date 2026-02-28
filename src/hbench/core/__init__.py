"""Core solver module."""
from .stiffness import compute_all_stiffness
from .assemble import assemble_global_system, build_hanging_node_projection
from .solve_system import solve_linear_system
from .fe_utils import element_dofs, element_compliance_terms, count_free_unknowns
from .filtering import filter_sensitivities
from .optimizers import oc_update
from .amr_policy import compute_r_amr, select_paper_marks, should_adapt
