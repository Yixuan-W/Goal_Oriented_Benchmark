"""Marking strategies for refinement."""
import numpy as np

def mark_dorfler(element_errors: np.ndarray, theta: float = 0.5) -> list:
    """
    Dörfler marking (Bulk Criterion).
    Selects the minimal set of elements such that their combined error 
    is at least theta fraction of the total error.
    
    Parameters
    ----------
    element_errors : array of scalar errors per element.
    theta : float (0.0 to 1.0).
    
    Returns
    -------
    list of element indices to refine.
    """
    # Sort errors descending
    sorted_indices = np.argsort(element_errors)[::-1]
    sorted_errors = element_errors[sorted_indices]
    
    total_error = np.sum(sorted_errors)
    target_error = theta * total_error
    
    current_sum = 0.0
    mark_count = 0
    
    for err in sorted_errors:
        current_sum += err
        mark_count += 1
        if current_sum >= target_error:
            break
            
    return sorted_indices[:mark_count].tolist()

def mark_max_fraction(element_errors: np.ndarray, fraction: float = 0.1) -> list:
    """
    Simple approach: Mark the top X% of elements with highest error.
    """
    n_elems = len(element_errors)
    n_mark = int(np.ceil(fraction * n_elems))
    
    sorted_indices = np.argsort(element_errors)[::-1]
    return sorted_indices[:n_mark].tolist()

def mark_relative_threshold(element_errors: np.ndarray, theta: float = 0.5) -> list:
    """
    Marks elements where error > theta * max_error.
    Common in engineering (Zienkiewicz-Zhu).
    """
    max_err = np.max(element_errors)
    threshold = theta * max_err
    return np.flatnonzero(element_errors > threshold).tolist()


def mark_coarsen_groups(
    element_errors: np.ndarray,
    coarsenable_groups: list[list[int]],
    fraction: float = 0.1,
    max_ratio: float = 0.25,
) -> list[list[int]]:
    """
    Mark coarsenable groups with *lowest* mean error for coarsening.
    Returns the bottom `fraction` of groups when sorted by mean error (ascending).

    Parameters
    ----------
    element_errors : (n_elems,) array of per-element error indicators.
    coarsenable_groups : list of groups; each group is 4 element indices (siblings).
    fraction : float in (0, 1]. Fraction of groups to mark (e.g. 0.1 = bottom 10%).
    max_ratio : float in (0, 1]. Only groups with mean error <= max_ratio * max_error
        are eligible for coarsening.

    Returns
    -------
    List of groups to coarsen (each group = 4 element indices).
    """
    if not coarsenable_groups:
        return []

    errors = np.asarray(element_errors)
    if errors.size == 0:
        return []

    max_err = float(np.max(errors))
    if max_err <= 0.0:
        return []

    eligible = []
    threshold = max_ratio * max_err
    for grp in coarsenable_groups:
        mean_err = float(np.mean(errors[grp]))
        if mean_err <= threshold:
            eligible.append((mean_err, grp))

    if not eligible:
        return []

    n_mark = int(np.floor(fraction * len(eligible)))
    if n_mark <= 0:
        return []

    eligible.sort(key=lambda t: t[0])
    return [grp for _, grp in eligible[:n_mark]]
