"""Collect T4/T7 only, using full-episode clearance-gated oracle trajectories."""
import sys
import collect_strategy_replacement as collector
import oracle_strategy_drawer as original_drawer
from oracle_strategy_drawer_clearance import DrawerStrategyOracle


def main():
    if '--task' not in sys.argv or sys.argv[sys.argv.index('--task')+1] not in ('T4','T7'):
        raise ValueError('Clearance replacement collection is restricted to T4 and T7')
    previous=original_drawer.DrawerStrategyOracle
    try:
        original_drawer.DrawerStrategyOracle=DrawerStrategyOracle
        collector.main()
    finally:
        original_drawer.DrawerStrategyOracle=previous


if __name__=='__main__': main()
