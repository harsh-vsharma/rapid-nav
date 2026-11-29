"""Tests of the experiment matrices and their statistics (pure Python, no ROS)."""

import json
import os

from rapid_nav_tools import experiments as ex

CONFIG = os.path.join(os.path.dirname(__file__), '..', 'config', 'experiments')


def matrix(name):
    return ex.load_matrix(os.path.join(CONFIG, name + '.yaml'))


def test_counts_of_the_shipped_matrices():
    assert len(ex.expand(matrix('m1'))) == 135
    assert len(ex.expand(matrix('m2'))) == 45
    assert len(ex.expand(matrix('pilot'))) == 4


def test_repeats_are_the_outer_loop_and_each_cell_once_per_repeat():
    m = matrix('m1')
    runs = ex.expand(m)
    cells = len(m['scenarios']) * len(m['controllers']) * len(m['hazards'])
    for repeat in range(1, m['repeats'] + 1):
        block = runs[(repeat - 1) * cells:repeat * cells]
        assert {r['repeat'] for r in block} == {repeat}
        keys = {(r['scenario'], r['controller'], r['hazards']) for r in block}
        assert len(keys) == cells


def test_same_seed_same_order_and_other_seed_other_order():
    m = matrix('m1')
    assert ex.expand(m) == ex.expand(dict(m))
    other = dict(m, seed=8)
    assert [ex.run_key(r) for r in ex.expand(other)] != [ex.run_key(r) for r in ex.expand(m)]


def test_cells_are_shuffled_inside_a_repeat():
    m = matrix('m1')
    first = [(r['scenario'], r['controller'], r['hazards']) for r in ex.expand(m)[:27]]
    assert first != sorted(first)


def test_more_repeats_keep_the_earlier_order():
    m = matrix('m1')
    short = ex.expand(dict(m, repeats=2))
    assert ex.expand(m)[:len(short)] == short


def test_unquoted_off_in_yaml_stays_the_word_off(tmp_path):
    path = tmp_path / 'm.yaml'
    path.write_text('name: x\nscenarios: [crossing]\ncontrollers: [dwb]\n'
                    'hazards: [off, oracle]\nrepeats: 1\n')
    assert ex.load_matrix(str(path))['hazards'] == ['off', 'oracle']
    assert matrix('pilot')['hazards'] == ['off', 'oracle']


def test_track_check_only_on_flow_runs_of_m2():
    assert all(r['track_check'] == (r['hazards'] == 'flow') for r in ex.expand(matrix('m2')))
    assert not any(r['track_check'] for r in ex.expand(matrix('m1')))
    assert matrix('m2')['rtf'] == 0.25


def test_pending_skips_good_rows_and_runs_tried_twice(tmp_path):
    m = matrix('pilot')
    runs = ex.expand(m)
    index = str(tmp_path / 'index.csv')
    (tmp_path / 'b1').mkdir()
    ex.append_index(index, dict(runs[0], bundle='b1', exit_code=0, wall_s=1, valid=1))
    ex.append_index(index, dict(runs[1], bundle='', exit_code=1, wall_s=1, valid=''))
    rows = ex.read_index(index)
    todo = ex.pending(m, rows, str(tmp_path))
    assert [ex.run_key(r) for r in todo] == [ex.run_key(r) for r in runs[1:]]
    ex.append_index(index, dict(runs[1], bundle='', exit_code=1, wall_s=1, valid=''))
    todo = ex.pending(m, ex.read_index(index), str(tmp_path))
    assert [ex.run_key(r) for r in todo] == [ex.run_key(r) for r in runs[2:]]


def test_a_good_row_whose_bundle_is_gone_is_pending(tmp_path):
    m = matrix('pilot')
    runs = ex.expand(m)
    index = str(tmp_path / 'index.csv')
    ex.append_index(index, dict(runs[0], bundle='missing', exit_code=0, wall_s=1, valid=1))
    todo = ex.pending(m, ex.read_index(index), str(tmp_path))
    assert len(todo) == 4


def test_command_line_append_and_pending(tmp_path, capsys):
    path = os.path.join(CONFIG, 'pilot.yaml')
    index = str(tmp_path / 'index.csv')
    assert ex.main(['append', index, 'crossing', 'dwb', 'off', '1', 'b1', '0', '115', '1']) == 0
    (tmp_path / 'b1').mkdir()
    assert ex.read_index(index)[0]['wall_s'] == '115'
    assert ex.main(['pending', path, str(tmp_path)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 3 and not any(
        line.startswith('crossing\tdwb\toff\t1\t') for line in lines)


# --- statistics -------------------------------------------------------------------------------

def test_wilson_known_values():
    low, high = ex.wilson(4, 5)
    assert abs(low - 0.376) < 0.001 and abs(high - 0.964) < 0.001
    assert ex.wilson(0, 0)[0] != ex.wilson(0, 0)[0]
    low, high = ex.wilson(5, 5)
    assert abs(low - 0.566) < 0.001 and high == 1.0


def test_bootstrap_of_a_constant_difference_has_zero_width():
    mean, low, high = ex.bootstrap_mean([0.25] * 5)
    assert mean == low == high == 0.25


def test_bootstrap_is_seeded_and_brackets_the_mean():
    values = [0.1, 0.4, -0.2, 0.3, 0.5, 0.0]
    first = ex.bootstrap_mean(values)
    assert first == ex.bootstrap_mean(values)
    assert first[1] <= first[0] <= first[2]


def test_too_few_pairs():
    assert ex.bootstrap_mean([1.0, 2.0]) is None
    assert ex.interval_words(None) == 'too few pairs'
    assert ex.interval_words((0.2, 0.1, 0.3)) == 'the interval excludes zero'
    assert ex.interval_words((0.0, -0.1, 0.1)) == 'the interval includes zero'
    assert ex.interval_words((0.2, 0.1, 0.3), 9) == 'the interval excludes zero (few pairs)'
    assert ex.interval_words((0.0, -0.1, 0.1), 3) == 'the interval includes zero (few pairs)'
    assert ex.interval_words((0.2, 0.1, 0.3), 10) == 'the interval excludes zero'


def write_bundle(path, goals, validity_ok=True, nested=False):
    os.makedirs(str(path), exist_ok=True)
    target = path / 'nav_run' if nested else path
    os.makedirs(str(target), exist_ok=True)
    data = {'rtf': 1.0, 'goals': goals,
            'validity': [{'check': 'walker_1 started',
                          'verdict': 'PASS' if validity_ok else 'FAIL'}]}
    with open(str(target / 'results.json'), 'w') as handle:
        json.dump(data, handle)


def goal(ok=True, collisions=0, clearance=0.4, approach=0.6, time=20.0):
    return {'truth_success': ok, 'collision_episodes': collisions,
            'min_clearance_dynamic_m': clearance, 'closest_approach_m': approach, 'time_s': time}


def test_parse_bundle_fields(tmp_path):
    write_bundle(tmp_path / 'b', [goal(), goal(collisions=1, clearance=-0.05, time=30.0)])
    run = ex.parse_bundle(str(tmp_path / 'b'))
    assert run['valid'] and run['success']
    assert run['collisions'] == 1 and run['goals_reached'] == 2
    assert abs(run['min_clearance'] + 0.05) < 1e-9 and run['time'] == 25.0


def test_parse_bundle_of_a_track_check_bundle(tmp_path):
    write_bundle(tmp_path / 'b', [goal()], nested=True)
    assert ex.parse_bundle(str(tmp_path / 'b'))['valid']


def test_invalid_validity_and_missing_field_are_reported(tmp_path):
    write_bundle(tmp_path / 'bad', [goal()], validity_ok=False)
    run = ex.parse_bundle(str(tmp_path / 'bad'))
    assert not run['valid'] and 'validity' in run['reason']
    write_bundle(tmp_path / 'old', [{'truth_success': True, 'time_s': 5.0}])
    run = ex.parse_bundle(str(tmp_path / 'old'))
    assert not run['valid'] and 'missing field' in run['reason']
    assert not ex.parse_bundle(str(tmp_path / 'nothing'))['valid']


def test_parse_a_real_like_bundle(tmp_path):
    here = os.path.join(os.path.dirname(__file__), 'data', 'experiments', 'real_like.json')
    os.makedirs(str(tmp_path / 'b'))
    with open(here) as source, open(str(tmp_path / 'b' / 'results.json'), 'w') as target:
        target.write(source.read())
    run = ex.parse_bundle(str(tmp_path / 'b'))
    assert run['valid'] and run['success'] and run['collisions'] == 1
    assert abs(run['min_clearance'] + 0.058087) < 1e-4


def record(hazards, repeat, valid=True, clearance=0.3, collisions=0, success=True,
           scenario='crossing', controller='dwb'):
    return {'scenario': scenario, 'controller': controller, 'hazards': hazards, 'repeat': repeat,
            'valid': valid, 'min_clearance': clearance, 'collisions': collisions,
            'success': success, 'time': 20.0, 'closest_approach': 0.5}


def test_invalid_runs_are_excluded_and_counted():
    records = [record('off', 1), record('off', 2), record('off', 3, valid=False),
               record('off', 4, clearance=0.1, success=False)]
    cell = ex.cell_stats(records)[0]
    assert cell['runs'] == 4 and cell['n_valid'] == 3 and cell['excluded'] == 1
    assert cell['success'] == 2
    assert abs(cell['min_clearance_mean'] - (0.3 + 0.3 + 0.1) / 3) < 1e-9
    assert cell['min_clearance_median'] == 0.3


def test_pairs_match_by_repeat_and_drop_invalid_partners():
    records = []
    for repeat in range(1, 6):
        records.append(record('off', repeat, clearance=0.1))
        records.append(record('oracle', repeat, clearance=0.4, valid=repeat != 3))
    clearance, collisions, repeats = ex.paired_differences(
        records, 'crossing', 'dwb', 'oracle', 'off')
    assert repeats == [1, 2, 4, 5]
    assert all(abs(d - 0.3) < 1e-9 for d in clearance) and collisions == [0, 0, 0, 0]
    rows, pooled = ex.pair_stats(records)
    assert rows[0]['n_pairs'] == 4 and pooled[0]['n_pairs'] == 4
    mean, low, high = rows[0]['clearance']
    assert abs(mean - 0.3) < 1e-9 and abs(high - low) < 1e-9


def test_too_few_pairs_in_a_cell_but_pooled_has_enough():
    records = []
    for scenario in ('crossing', 'head_on'):
        for repeat in (1, 2):
            records.append(record('off', repeat, scenario=scenario))
            records.append(record('oracle', repeat, clearance=0.5, scenario=scenario))
    rows, pooled = ex.pair_stats(records)
    assert all(r['clearance'] is None for r in rows)
    assert pooled[0]['n_pairs'] == 4 and pooled[0]['clearance'] is not None


def test_tables_are_markdown():
    cells = ex.cell_stats([record('off', 1), record('off', 2)])
    header, rows = ex.cell_table_rows(cells)
    text = ex.markdown_table(header, rows)
    assert text.startswith('| scenario') and '1.00 [0.34, 1.00]' in text


# ---------------------------------------------------------------------------------------------
# Social navigation metrics
# ---------------------------------------------------------------------------------------------

SOCIAL = {'path_length_m': 9.5, 'time_s': 40.0, 'min_person_distance_m': 0.8,
          'intimate_time_s': 0.0, 'personal_time_s': 3.2, 'path_irregularity_rad_per_m': 0.4}


def test_old_bundles_parse_with_no_social_metrics(tmp_path):
    write_bundle(tmp_path / 'b', [goal()])
    run = ex.parse_bundle(str(tmp_path / 'b'))
    assert run['valid']
    for key, _ in ex.SOCIAL_FIELDS:
        assert run[key] is None


def test_new_bundles_carry_the_social_metrics(tmp_path):
    write_bundle(tmp_path / 'b', [goal()])
    path = tmp_path / 'b' / 'results.json'
    with open(str(path)) as handle:
        data = json.load(handle)
    data['social'] = dict(SOCIAL, min_person_distance_m=None)
    with open(str(path), 'w') as handle:
        json.dump(data, handle)
    run = ex.parse_bundle(str(tmp_path / 'b'))
    assert run['valid']
    assert run['path_length'] == 9.5 and run['personal_time'] == 3.2
    assert run['intimate_time'] == 0.0 and run['path_irregularity'] == 0.4
    assert run['min_person_distance'] is None


def social_record(hazards, repeat, intimate, personal, **kwargs):
    r = record(hazards, repeat, **kwargs)
    r.update(path_length=10.0, min_person_distance=1.0, intimate_time=intimate,
             personal_time=personal, path_irregularity=0.5)
    return r


def test_social_cell_stats_and_intrusion_rate():
    records = [social_record('off', 1, 0.0, 2.0), social_record('off', 2, 1.0, 4.0),
               social_record('off', 3, 0.0, 6.0), record('off', 4)]
    cell = ex.cell_stats(records)[0]
    assert cell['personal_time_n'] == 3 and cell['personal_time_mean'] == 4.0
    assert abs(cell['personal_time_sd'] - 2.0) < 1e-9
    assert cell['intimate_free'] == 2 and abs(cell['intimate_free_rate'] - 2 / 3) < 1e-9
    assert cell['intimate_free_ci'] == ex.wilson(2, 3)
    header, rows = ex.social_cell_rows([cell])
    assert len(rows[0]) == len(header)


def test_social_pairs_by_repeat():
    records = []
    for repeat in range(1, 5):
        records.append(social_record('oracle', repeat, 0.0, 1.0))
        records.append(social_record('off', repeat, 0.5, 3.0))
    rows, pooled = ex.pair_stats(records, [('oracle', 'off')])
    n, interval = rows[0]['social']['personal_time']
    assert n == 4 and interval == (-2.0, -2.0, -2.0)
    assert pooled[0]['social']['intimate_time'][1][0] == -0.5
    header, table = ex.social_pair_rows(rows)
    assert len(table) == len(ex.SOCIAL_FIELDS) and len(table[0]) == len(header)
    # records without the metrics give no social rows
    plain = [record('oracle', r) for r in range(1, 4)] + [record('off', r) for r in range(1, 4)]
    rows, _ = ex.pair_stats(plain, [('oracle', 'off')])
    assert ex.social_pair_rows(rows)[1] == []


# ---------------------------------------------------------------------------------------------
# Hazard profiles, jitter, M4 and M5
# ---------------------------------------------------------------------------------------------

REFERENCE = os.path.join(os.path.dirname(__file__), 'data', 'experiments',
                         'expand_reference.json')


def test_old_matrices_expand_exactly_as_before():
    """pilot, m1, m2 and m3 give the same runs as before profiles and jitter existed."""
    with open(REFERENCE) as handle:
        reference = json.load(handle)
    for name, rows in reference.items():
        runs = ex.expand(matrix(name))
        assert [[r['scenario'], r['controller'], r['hazards'], r['repeat'], r['rtf'],
                 r['track_check']] for r in runs] == rows
        assert all(r['options'] == [] and r['scenario_seed'] is None
                   and r['launch_hazards'] == r['hazards'] for r in runs)


def test_old_matrices_tsv_keeps_its_first_columns(capsys):
    assert ex.main(['expand', os.path.join(CONFIG, 'pilot.yaml')]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 4
    for line in lines:
        fields = line.split('\t')
        assert len(fields) == 8 and fields[6] == fields[2] and fields[7] == ''


def test_profiles_map_to_launch_values_and_switches():
    assert ex.hazard_profile('fused') == ('fused', [])
    assert ex.hazard_profile('fused_const_sigma') == ('fused', ['--sigma-mode', 'constant'])
    assert ex.hazard_profile('fused_no_gov') == ('fused', ['--no-governor'])
    assert ex.hazard_profile('oracle_h0') == ('oracle', ['--horizon', '0.0'])
    assert ex.hazard_profile('oracle_h1') == ('oracle', ['--horizon', '1.0'])
    assert ex.hazard_profile('lidar_kf_gov') == ('lidar_kf_gov', [])
    run = {'hazards': 'fused_no_gov', 'scenario_seed': None}
    assert ex.smoke_options(run, {}) == ['--label', 'fused_no_gov', '--no-governor']


def test_jitter_seed_is_deterministic_and_shared_by_the_cells_of_a_repeat():
    assert ex.jitter_seed(11, 'crossing', 3) == ex.jitter_seed(11, 'crossing', 3)
    assert ex.jitter_seed(11, 'crossing', 3) != ex.jitter_seed(11, 'crossing', 4)
    assert ex.jitter_seed(11, 'crossing', 3) != ex.jitter_seed(12, 'crossing', 3)
    runs = ex.expand(matrix('m4'))
    seeds = {}
    for r in runs:
        seeds.setdefault((r['scenario'], r['repeat']), set()).add(r['scenario_seed'])
        assert '--scenario-seed' in r['options']
        assert r['options'][r['options'].index('--scenario-seed') + 1] == str(r['scenario_seed'])
    assert all(len(s) == 1 for s in seeds.values())
    assert len({next(iter(s)) for s in seeds.values()}) == len(seeds)
    assert ex.expand(matrix('m4')) == runs


def test_m4_and_m5():
    m4, m5 = matrix('m4'), matrix('m5')
    assert len(ex.expand(m4)) == 3 * 3 * 6 * 10
    assert len(ex.expand(m5)) == 2 * 2 * 7 * 10
    for m, seed in ((m4, 11), (m5, 13)):
        assert m['rtf'] == 1.0 and m['seed'] == seed and m['jitter']
        assert (m['flow_backend'], m['flow_device']) == ('frame_route', 'cuda')
        for r in ex.expand(m):
            assert r['options'][-4:] == ['--flow-backend', 'frame_route', '--flow-device', 'cuda']
    assert m4['controllers'] == ['dwb', 'rpp', 'mppi']
    assert m4['hazards'] == ['off', 'lidar_kf', 'oracle_static', 'oracle', 'flow', 'fused']
    assert m5['hazards'] == ['fused', 'fused_const_sigma', 'fused_no_gov', 'lidar_kf_gov',
                             'oracle', 'oracle_h0', 'oracle_h1']
    const = [r for r in ex.expand(m5) if r['hazards'] == 'fused_const_sigma'][0]
    assert const['launch_hazards'] == 'fused'
    assert const['options'][:4] == ['--label', 'fused_const_sigma', '--sigma-mode', 'constant']
