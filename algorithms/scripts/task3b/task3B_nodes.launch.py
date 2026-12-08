#!/usr/bin/env python3

'''
*****************************************************************************************
*
*                   ===============================================
*                         StrataCobot (SC) Theme (eYRC 2026-27)
*                   ===============================================
*
*  This launch file starts the four Task 3B nodes of StrataCobot (SC) Theme (eYRC 2026-27).
*
*****************************************************************************************
'''

# Team ID:          1877
# Author List:      Siri Mahantesh Kittur Math
# Filename:         task3B_nodes.launch.py
# Functions:        generate_launch_description
# Nodes:            task3B_perception.py, task3B_manipulation.py,
#                   task3B_planning.py, task3B_navigation.py (package: algorithms)

# Start this only AFTER the evaluator has printed "Ready". Ctrl+C in this one terminal stops all
# four nodes, which is what the evaluator waits for between the two runs.
#
# Order: perception first (the arm reads the ore transforms it publishes when it starts), then the
# arm, then the eBot's planner and follower. Every node waits for its own inputs, so the short
# delays only keep the start-up logs readable; they are not needed for correctness.

from launch import LaunchDescription
from launch.actions import TimerAction
from launch_ros.actions import Node


PACKAGE = 'algorithms'


def _node(executable):
    '''One of our scripts, with its log printed in this terminal (prefixed by its name).'''
    return Node(
        package=PACKAGE,
        executable=executable,                 # node names stay the ones set in the scripts
        output='screen',
        emulate_tty=True,
    )


def generate_launch_description():
    '''
    Description:    Starts perception at once, the arm 1 s later, and the eBot planner and
                    follower 1.5 s later.

    Returns:
        LaunchDescription:  the four nodes
    '''
    return LaunchDescription([
        _node('task3B_perception.py'),
        TimerAction(period=1.0, actions=[_node('task3B_manipulation.py')]),
        TimerAction(period=1.5, actions=[_node('task3B_planning.py'),
                                         _node('task3B_navigation.py')]),
    ])
