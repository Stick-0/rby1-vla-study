"""Use the direction-aware drawer opening validator with the original collector."""
import collect_strategy_replacement as collector
import oracle_strategy_drawer as original_drawer
from oracle_strategy_drawer_v2 import DrawerStrategyOracle


def main():
    # The collector imports its oracle inside main after starting Isaac.
    # Only the requested drawer measurement revision is substituted here.
    previous = original_drawer.DrawerStrategyOracle
    try:
        original_drawer.DrawerStrategyOracle = DrawerStrategyOracle
        collector.main()
    finally:
        original_drawer.DrawerStrategyOracle = previous


if __name__ == '__main__':
    main()
