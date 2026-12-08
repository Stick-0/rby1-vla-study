"""Check that the additive revision routes to the audited collector and restores imports."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'vla'), str(ROOT / 'lightwheel_rby1_transfer/vla_lab/scripts')]
import collect_strategy_replacement_v3 as collector_v3
import run_strategy_replacement_v3 as pipeline_v3


class RevisionRoutingTests(unittest.TestCase):
    def test_collector_uses_revision_and_restores_original_on_error(self):
        original = collector_v3.original_drawer.DrawerStrategyOracle
        def fail():
            self.assertIs(collector_v3.original_drawer.DrawerStrategyOracle,
                          collector_v3.DrawerStrategyOracle)
            raise ValueError('simulated pilot failure')
        with patch.object(collector_v3.collector, 'main', side_effect=fail):
            with self.assertRaisesRegex(ValueError, 'simulated pilot failure'):
                collector_v3.main()
        self.assertIs(collector_v3.original_drawer.DrawerStrategyOracle, original)

    def test_pipeline_uses_new_run_and_collector(self):
        p = pipeline_v3.pipeline
        before = (p.RUN, p.COLLECTOR, p.freeze, p.REPLACED)
        def check():
            self.assertEqual(p.RUN.name, 'grasp_strategy_replacement_v3_20261204')
            self.assertEqual(p.COLLECTOR, ROOT / 'lightwheel_rby1_transfer/vla_lab/scripts/collect_strategy_replacement_v3.py')
            self.assertIs(p.freeze, pipeline_v3.freeze)
            self.assertEqual(p.REPLACED, ('T7', 'T10', 'T3', 'T4'))
        try:
            with patch.object(p, 'main', side_effect=check), patch.object(pipeline_v3.signal, 'signal'):
                pipeline_v3.main()
        finally:
            p.RUN, p.COLLECTOR, p.freeze, p.REPLACED = before


if __name__ == '__main__':
    unittest.main(verbosity=2)
