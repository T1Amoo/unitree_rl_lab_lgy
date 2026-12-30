"""V8 all-joint campaign collector; waits for LB+START, then START."""
import coverage_campaign
from highspeed_collect import main

if __name__=='__main__':
    main(profile_module=coverage_campaign)
