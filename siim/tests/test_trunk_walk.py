"""The trunk walk of extract_channel and basin_history_data: the primary-receiver tree by its own upstream count."""
import numpy as np
import pytest

from siim import siim2d
from siim._core.outputs import _donor_lists, _sanitized_receivers, _trunk_donors, _trunk_nodes


def _run(mode):
    m = siim2d.siim(dict(mode=mode, Lx=20e3, Ly=20e3, nx=41, ny=41, T=3e5, nt=61, nt_out=2, seed=3, zELA=1200.0,
                         progress_bar=False))
    m.run()
    return m


def _area_walk(rec, area, outlet):
    """The walk extract_channel made before: up the largest-area_out donor, ties to the lowest index."""
    donors = _donor_lists(rec)
    path = [int(outlet)]
    while donors[path[-1]]:
        path.append(max(donors[path[-1]], key=lambda d: area[d]))
    return np.array(path[::-1])


@pytest.mark.pin
def test_single_flow_trunk_is_the_area_walk():
    """Under single-flow routing the tree's count is area_out over the cell area, so every ranked trunk is the walk
    up the largest-area_out donor, node for node."""
    m = _run('B')
    assert m.flow_routing == 'single'
    rec, area = _sanitized_receivers(m.receivers_out[-1]), m.area_out[-1].ravel()
    for r in range(4):
        ch = m.extract_channel(i=-1, basin_rank=r)
        assert np.array_equal(ch.nodes, _area_walk(rec, area, ch.nodes[-1]))


def _tree_count(rec):
    """Each node's upstream node count in the primary-receiver tree, itself included, by walking every node down to
    its outlet (independent of siim's kernels)."""
    count = np.zeros(rec.size, int)
    for j in range(rec.size):
        count[j] += 1
        while rec[j] != j:
            j = rec[j]
            count[j] += 1
    return count


def test_mfd_trunk_climbs_the_primary_tree_by_its_count():
    """Under MFD each trunk step up is the donor with the largest primary-tree count (ties to the lowest index), the
    head has no primary donor, a given outlet walks the same trunk as its ranked basin, and the walk by area_out,
    which MFD spreads over several receivers, gives a different trunk somewhere."""
    m = _run('D')
    assert m.flow_routing == 'mfd'
    rec, area = _sanitized_receivers(m.receivers_out[-1]), m.area_out[-1].ravel()
    donors, count = _donor_lists(rec), _tree_count(rec)
    differs = False
    for r in range(4):
        ch = m.extract_channel(i=-1, basin_rank=r)
        assert not donors[ch.nodes[0]]
        for up, down in zip(ch.nodes[:-1], ch.nodes[1:]):
            assert up == min(donors[down], key=lambda d: (-count[d], d))
        assert np.array_equal(m.extract_channel(i=-1, outlet=int(ch.nodes[-1])).nodes, ch.nodes)
        differs |= not np.array_equal(ch.nodes, _area_walk(rec, area, ch.nodes[-1]))
    assert differs


def test_a_given_outlet_must_be_a_node_with_a_donor():
    """extract_channel refuses an outlet off the grid, one that is not an integer, or one with no donor, rather than
    fitting an empty or neighbouring channel."""
    m = _run('B')
    head = int(m.extract_channel(i=-1).nodes[0])
    for bad in (-1, m.grid_nx * m.grid_ny, head, float(head), 2.5):
        with pytest.raises(ValueError):
            m.extract_channel(i=-1, outlet=bad)


def test_trunk_donors_refuse_a_cycle_or_an_index_off_the_grid():
    """A receiver array with a cycle has no tree, and one with an index off the grid would be read out of bounds by
    the kernels: both refused."""
    for bad in ([1, 2, 1, 3], [0, -1, 1], [0, 3, 1]):
        with pytest.raises(ValueError):
            _trunk_donors(np.array(bad))
    assert np.array_equal(_trunk_nodes(_trunk_donors(np.array([0, 0, 1, 1])), 0), [2, 1, 0])
