"""Run one controlled map pair with both colonies starting from the same saved morning."""
from check_midday import EXPERIMENT, SCHEDULES, check_arm, check_map, verify_trajectory
from run_long import main


if __name__ == '__main__':
    main(arms={SCHEDULES[0]:('uneven','train-long'), SCHEDULES[1]:('uneven','train-midday')},
         experiment=EXPERIMENT, map_check=check_map, arm_check=check_arm,
         archive_check=verify_trajectory, description=__doc__)
