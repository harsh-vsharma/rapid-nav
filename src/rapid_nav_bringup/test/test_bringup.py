"""Checks of the bringup package: the EKF configuration and the simulation launch file."""

import importlib.util
import os

from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.utilities import perform_substitutions
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters
import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = os.path.normpath(os.path.join(HERE, '..'))
EKF = os.path.join(PACKAGE, 'config', 'ekf.yaml')
SIM_LAUNCH = os.path.join(PACKAGE, 'launch', 'sim.launch.py')

EXPECTED_ARGUMENTS = {
    'world', 'headless', 'rviz', 'odom_tf', 'x', 'y', 'yaw', 'planning',
    'navigation', 'controller', 'scenario', 'rtf', 'hazards', 'perception', 'flow_backend',
    'flow_device', 'governor', 'hazard_horizon', 'sigma_mode', 'scenario_seed',
}


def load_ekf_parameters():
    """Return the ros__parameters of ekf_filter_node."""
    with open(EKF, encoding='utf-8') as handle:
        document = yaml.safe_load(handle)
    return document['ekf_filter_node']['ros__parameters']


def test_ekf_config_loads_with_the_expected_frames():
    """ekf.yaml names the odom and base frames the TF tree uses."""
    parameters = load_ekf_parameters()
    assert parameters['odom_frame'] == 'odom'
    assert parameters['base_link_frame'] == 'base_footprint'
    assert parameters['publish_tf'] is True
    assert parameters['two_d_mode'] is True
    assert parameters['use_sim_time'] is True


def test_ekf_fusion_masks_are_fifteen_elements():
    """The wheels fuse vx and vy; the IMU fuses yaw rate and forward acceleration."""
    parameters = load_ekf_parameters()
    odom_config = parameters['odom0_config']
    imu_config = parameters['imu0_config']
    assert len(odom_config) == 15
    assert len(imu_config) == 15
    assert [i for i, flag in enumerate(odom_config) if flag] == [6, 7]
    assert [i for i, flag in enumerate(imu_config) if flag] == [11, 12]
    assert parameters['imu0_remove_gravitational_acceleration'] is True


def load_sim_launch():
    """Import sim.launch.py of this package."""
    spec = importlib.util.spec_from_file_location('sim_launch', SIM_LAUNCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def context_for(description, **values):
    """Return a launch context with every declared argument at its default, then the values."""
    context = LaunchContext()
    for entity in description.entities:
        if isinstance(entity, DeclareLaunchArgument):
            context.launch_configurations[entity.name] = ''.join(
                part.perform(context) for part in entity.default_value)
    context.launch_configurations.update({key: str(value) for key, value in values.items()})
    return context


def executables(entities, context):
    """Return the executables of the Node actions and the file names of the included launches."""
    names = set()
    for entity in entities:
        if isinstance(entity, Node):
            names.add(entity.node_executable)
        elif isinstance(entity, IncludeLaunchDescription):
            # The source keeps its path as substitutions until the launch runs.
            location = entity.launch_description_source._LaunchDescriptionSource__location
            names.add(os.path.basename(perform_substitutions(context, location)))
    return names


def node_parameters(node, context):
    """Return the evaluated parameter dictionaries of a Node action merged into one."""
    merged = {}
    for item in evaluate_parameters(context, node._Node__parameters):
        if isinstance(item, dict):
            merged.update(item)
    return merged


def sim_entities(**values):
    """Return the executables sim.launch.py starts for the argument values."""
    module = load_sim_launch()
    context = context_for(module.generate_launch_description(), **values)
    return executables(module.launch_setup(context), context)


def navigation_entities(**values):
    """Return the executables navigation.launch.py starts for the argument values."""
    module, _ = load_navigation_launch()
    context = context_for(module.generate_launch_description(), **values)
    return executables(module.launch_setup(context), context)


def test_sim_launch_declares_the_arguments():
    """sim.launch.py declares the arguments of the simulation."""
    description = load_sim_launch().generate_launch_description()
    declared = {entity.name for entity in description.entities
                if isinstance(entity, DeclareLaunchArgument)}
    assert declared == EXPECTED_ARGUMENTS


def load_navigation_launch():
    """Import navigation.launch.py of the installed navigation package."""
    from ament_index_python.packages import get_package_share_directory
    share = get_package_share_directory('rapid_nav_navigation')
    spec = importlib.util.spec_from_file_location(
        'navigation_launch', os.path.join(share, 'launch', 'navigation.launch.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, os.path.join(share, 'config', 'navigation.yaml')


def written_config(hazards, controller='dwa', horizon=None):
    """Return the YAML navigation_config writes for a hazards value."""
    module, config = load_navigation_launch()
    path = module.navigation_config(config, controller, True, 'tree.xml', hazards, horizon)
    try:
        with open(path, encoding='utf-8') as handle:
            return yaml.safe_load(handle)
    finally:
        os.remove(path)


def test_hazards_off_leaves_the_parameters_of_the_plain_stack():
    """With hazards off the plugin lists are the old ones and no hazard block is written."""
    data = written_config('off')
    glob = data['global_costmap']['global_costmap']['ros__parameters']
    loc = data['local_costmap']['local_costmap']['ros__parameters']
    assert glob['plugins'] == ['static_layer', 'obstacle_layer', 'inflation_layer']
    assert loc['plugins'] == ['obstacle_layer', 'inflation_layer']
    assert 'hazard_layer' not in glob
    assert 'hazard_layer' not in loc


def test_hazards_oracle_adds_the_layer_after_inflation():
    """With a hazard source the layer is the last plugin of both costmaps, with its block."""
    for mode in ('oracle', 'oracle_static', 'flow'):
        data = written_config(mode)
        glob = data['global_costmap']['global_costmap']['ros__parameters']
        loc = data['local_costmap']['local_costmap']['ros__parameters']
        assert glob['plugins'] == [
            'static_layer', 'obstacle_layer', 'inflation_layer', 'hazard_layer']
        assert loc['plugins'] == ['obstacle_layer', 'inflation_layer', 'hazard_layer']
        for section in (glob, loc):
            block = section['hazard_layer']
            assert block['plugin'] == 'rapid_nav_hazard::HazardLayer'
            assert block['max_cost'] == 252
            assert block['horizon_s'] == 2.0


def test_hazards_rejects_other_values():
    """An unknown hazards value is an error."""
    module, config = load_navigation_launch()
    try:
        module.navigation_config(config, 'dwa', True, 'tree.xml', 'radar')
    except RuntimeError as error:
        assert 'hazards' in str(error)
    else:
        raise AssertionError('expected RuntimeError')


@pytest.mark.parametrize('hazards', ['lidar_kf', 'lidar_kf_gov'])
def test_lidar_kf_starts_the_fusion_node_without_the_camera(hazards):
    """With lidar_kf the fusion node runs alone: no flow node (perception) and no flow tracker."""
    started = sim_entities(hazards=hazards, navigation='true', headless='true')
    assert 'fusion_node' in started
    assert 'flow_tracker' not in started
    assert 'perception.launch.py' not in started
    assert 'navigation.launch.py' in started


def test_fused_still_starts_the_camera_chain():
    """The fused source keeps the flow node, the tracker and the fusion node."""
    started = sim_entities(hazards='fused', headless='true')
    assert {'fusion_node', 'flow_tracker', 'perception.launch.py'} <= started


def test_governor_only_for_fused_and_lidar_kf_gov():
    """The speed governor runs with fused (unless switched off) and lidar_kf_gov, not lidar_kf."""
    assert 'ttc_governor' not in navigation_entities(hazards='lidar_kf')
    assert 'ttc_governor' not in navigation_entities(hazards='lidar_kf', governor='true')
    assert 'ttc_governor' in navigation_entities(hazards='lidar_kf_gov')
    assert 'ttc_governor' in navigation_entities(hazards='fused')
    assert 'ttc_governor' not in navigation_entities(hazards='fused', governor='false')
    assert 'ttc_governor' not in navigation_entities(hazards='oracle')


def test_lidar_kf_adds_the_hazard_layer():
    """The lidar-only sources feed the same hazard layer."""
    for mode in ('lidar_kf', 'lidar_kf_gov', 'fused'):
        data = written_config(mode)
        loc = data['local_costmap']['local_costmap']['ros__parameters']
        assert loc['plugins'] == ['obstacle_layer', 'inflation_layer', 'hazard_layer']


def test_mppi_is_the_follow_path_controller():
    """The mppi controller copies Nav2's MPPI block to FollowPath and drops the others."""
    params = written_config('off', 'mppi')['controller_server']['ros__parameters']
    follow = params['FollowPath']
    assert follow['plugin'] == 'nav2_mppi_controller::MPPIController'
    assert follow['motion_model'] == 'DiffDrive'
    assert follow['CostCritic']['consider_footprint'] is False
    assert set(follow['critics']) == {
        'ConstraintCritic', 'CostCritic', 'GoalCritic', 'GoalAngleCritic', 'PathAlignCritic',
        'PathFollowCritic', 'PathAngleCritic', 'PreferForwardCritic'}
    assert not [key for key in params if key.startswith('FollowPath_')]
    dwb = written_config('off', 'dwb')['controller_server']['ros__parameters']['FollowPath']
    assert (follow['vx_max'], follow['wz_max']) == (dwb['max_vel_x'], dwb['max_vel_theta'])
    assert follow['vx_min'] == dwb['min_vel_x']


def test_hazard_horizon_overrides_both_layers():
    """The hazard_horizon argument sets horizon_s in both costmaps; without it 2.0 stays."""
    for horizon in (0.0, 1.0):
        data = written_config('oracle', horizon=horizon)
        for costmap in ('global_costmap', 'local_costmap'):
            block = data[costmap][costmap]['ros__parameters']['hazard_layer']
            assert block['horizon_s'] == horizon
    data = written_config('oracle')
    assert data['local_costmap']['local_costmap']['ros__parameters'][
        'hazard_layer']['horizon_s'] == 2.0


def test_sigma_mode_reaches_the_flow_tracker_of_fused_only():
    """The sigma_mode reaches flow_tracker with fused; flow keeps its parameters as before."""
    module = load_sim_launch()
    description = module.generate_launch_description()
    for hazards, expected in (('fused', 'constant'), ('flow', None)):
        context = context_for(description, hazards=hazards, sigma_mode='constant',
                              headless='true')
        entities = module.launch_setup(context)
        tracker = [e for e in entities
                   if isinstance(e, Node) and e.node_executable == 'flow_tracker'][0]
        assert node_parameters(tracker, context).get('sigma_mode') == expected
    with pytest.raises(RuntimeError):
        module.launch_setup(context_for(description, sigma_mode='fixed'))


def test_scenario_seed_reaches_the_obstacle_driver():
    """The scenario_seed reaches obstacle_driver's seed; the default -1 means no jitter."""
    spec = importlib.util.spec_from_file_location(
        'scenario_launch', os.path.join(PACKAGE, 'launch', 'scenario.launch.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    description = module.generate_launch_description()
    for given, expected in ((None, -1), ('123', 123)):
        values = {'scenario': 'crossing'}
        if given is not None:
            values['scenario_seed'] = given
        context = context_for(description, **values)
        entities = module.launch_setup(context)
        driver = [e for e in entities
                  if isinstance(e, Node) and e.node_executable == 'obstacle_driver'][0]
        assert node_parameters(driver, context)['seed'] == expected
