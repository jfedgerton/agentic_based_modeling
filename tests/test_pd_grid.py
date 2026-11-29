"""Tests for the Prisoner's Dilemma Grid model."""

import pandas as pd
import pytest

from src.models.pd_grid import PDGridModel
from src.llm.provider import MockProvider
from src.utils.agent_panel import PD_PANEL_SCHEMA, AgentPanelWriter


class TestPDGridClassic:
    def test_model_creation(self):
        model = PDGridModel(width=5, height=5, agent_type="classic", seed=42)
        assert len(list(model.agents)) == 25

    def test_step_runs(self):
        model = PDGridModel(width=5, height=5, agent_type="classic", seed=42)
        model.step()
        model.step()
        data = model.datacollector.get_model_vars_dataframe()
        assert len(data) == 2

    def test_cooperation_rate_bounded(self):
        model = PDGridModel(width=10, height=10, agent_type="classic", seed=42)
        for _ in range(10):
            model.step()
        data = model.datacollector.get_model_vars_dataframe()
        assert all(0.0 <= r <= 1.0 for r in data["cooperation_rate"])

    def test_payoff_computation(self):
        model = PDGridModel(width=3, height=3, agent_type="classic",
                            initial_cooperation_prob=1.0, seed=42)
        model._compute_payoffs()
        # All cooperate: each agent gets 3 * num_neighbors
        for agent in model.agents:
            neighbors = model.grid.get_neighbors(
                agent.pos, moore=True, include_center=False)
            expected = 3 * len(neighbors)
            assert agent.payoff == expected


class TestPDGridLLM:
    def test_llm_model_creation(self):
        provider = MockProvider(game="pd", mode="reasoner", rate_limit_delay=0)
        model = PDGridModel(width=3, height=3, agent_type="llm", mode="reasoner",
                            llm_provider=provider, seed=42)
        assert len(list(model.agents)) == 9

    def test_llm_step_runs(self):
        provider = MockProvider(game="pd", mode="reasoner", rate_limit_delay=0)
        model = PDGridModel(width=3, height=3, agent_type="llm", mode="reasoner",
                            llm_provider=provider, seed=42)
        model.step()
        data = model.datacollector.get_model_vars_dataframe()
        assert len(data) == 1

    def test_requires_provider(self):
        with pytest.raises(ValueError, match="LLM provider required"):
            PDGridModel(width=3, height=3, agent_type="llm", seed=42)


class TestPDAgentPanel:
    @staticmethod
    def _run(tmp_path, width=5, height=5, steps=4):
        panel = AgentPanelWriter(tmp_path / "panel", schema=PD_PANEL_SCHEMA)
        model = PDGridModel(width=width, height=height, agent_type="classic",
                            panel_writer=panel, seed=42)
        for _ in range(steps):
            model.step()
        panel.close()
        return model, pd.read_parquet(panel.path)

    def test_panel_is_off_by_default(self):
        model = PDGridModel(width=5, height=5, agent_type="classic", seed=42)
        model.step()
        assert model.panel.enabled is False

    def test_one_row_per_agent_per_step(self, tmp_path):
        _, panel = self._run(tmp_path, width=5, height=5, steps=4)
        assert len(panel) == 25 * 4
        assert (panel.groupby("step").size() == 25).all()

    def test_agents_never_move(self, tmp_path):
        """PD places agents once; a moving agent would break the id-to-cell map."""
        _, panel = self._run(tmp_path, steps=4)
        assert (panel.groupby("agent_id")[["x", "y"]].nunique() == 1).all().all()

    def test_unique_id_maps_to_cell(self, tmp_path):
        """Agents are created row-major, so id determines the cell exactly."""
        height = 5
        _, panel = self._run(tmp_path, width=5, height=height, steps=1)
        first = panel.drop_duplicates("agent_id")
        assert (first["x"] == (first["agent_id"] - 1) // height).all()
        assert (first["y"] == (first["agent_id"] - 1) % height).all()

    def test_action_before_matches_previous_action(self, tmp_path):
        """decide() records the action it is replacing, advance() applies it."""
        _, panel = self._run(tmp_path, steps=4)
        p = panel.sort_values(["agent_id", "step"])
        prev_action = p.groupby("agent_id")["action"].shift(1)
        comparable = prev_action.notna()
        assert comparable.sum() > 0
        assert (p.loc[comparable, "action_before"] == prev_action[comparable]).all()

    def test_neighbour_counts_sum_to_neighbour_total(self, tmp_path):
        _, panel = self._run(tmp_path, steps=2)
        assert (panel["coop_count"] + panel["defect_count"]
                == panel["num_neighbors"]).all()


class TestPDSelfInteraction:
    """self_interaction adds one game against oneself (Nowak and May 1992)."""

    def _payoffs(self, **kw):
        m = PDGridModel(width=10, height=10, agent_type="classic", seed=123, **kw)
        m._compute_payoffs()
        return {a.unique_id: (a.action, a.payoff) for a in m.agents}

    def test_default_is_off_and_unchanged(self):
        assert PDGridModel(width=5, height=5, seed=123).self_interaction is False
        assert self._payoffs() == self._payoffs(self_interaction=False)
        a = PDGridModel(width=10, height=10, agent_type="classic", seed=123)
        b = PDGridModel(width=10, height=10, agent_type="classic", seed=123, self_interaction=False)
        for _ in range(10):
            a.step()
            b.step()
        assert a.datacollector.get_model_vars_dataframe().equals(b.datacollector.get_model_vars_dataframe())

    def test_adds_own_game(self):
        pm = {"CC": 3, "CD": 0, "DC": 5, "DD": 1}
        off, on = self._payoffs(), self._payoffs(self_interaction=True)
        assert {act for act, _ in off.values()} == {"COOPERATE", "DEFECT"}
        for uid, (act, pay) in off.items():
            assert on[uid][0] == act
            assert on[uid][1] == pay + (pm["CC"] if act == "COOPERATE" else pm["DD"])

    def test_nowak_may_classic_benchmark(self):
        # R=1, T=1.85, S=0, P=0, own game counted, 10 percent initial defectors.
        # Nowak and May report about 0.318 cooperators in the long run.
        tails = []
        for seed in [42, 43, 44, 45, 46]:
            m = PDGridModel(width=20, height=20, agent_type="classic", seed=seed, self_interaction=True,
                            initial_cooperation_prob=0.9,
                            payoff_matrix={"CC": 1, "CD": 0, "DC": 1.85, "DD": 0})
            for _ in range(100):
                m.step()
            tails.append(m.datacollector.get_model_vars_dataframe().cooperation_rate.values[50:].mean())
        assert 0.25 <= sum(tails) / 5 <= 0.40, tails


class TestResampleVariants:
    """Prompt variants of scripts/resample_states.py (no API, no archived data needed)."""

    @pytest.fixture
    def rs(self):
        import importlib.util
        import os
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "scripts", "resample_states.py")
        spec = importlib.util.spec_from_file_location("resample_states", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def _prompt(self, rs, arm, variant, own="DEFECT", cc=3, best="COOPERATE"):
        t, s2c, pm, si = rs.pd_variant(arm, variant)
        pay = rs.pd_payoff(own, cc, pm, si, variant)
        return rs.pd_prompt(t, s2c, own, cc, best, pay), s2c, pay

    def test_state_space(self, rs):
        assert len(rs.PD_STATE_SPACE) == len(set(rs.PD_STATE_SPACE)) == 32
        assert ("COOPERATE", 0, "COOPERATE") not in rs.PD_STATE_SPACE
        assert ("DEFECT", 8, "DEFECT") not in rs.PD_STATE_SPACE
        assert rs.PD_STATE_SPACE == sorted(rs.PD_STATE_SPACE)

    def test_baseline_equals_agent_prompt(self, rs):
        from types import SimpleNamespace
        from src.agents.llm_pd import LLMPDAgent
        for arm in ["calculator", "reasoner", "roleplayer"]:
            for own, cc, best in rs.PD_STATE_SPACE:
                prompt, _, pay = self._prompt(rs, arm, "baseline", own, cc, best)
                obs = {"my_action": own, "my_payoff": pay, "coop_count": cc, "defect_count": 8 - cc,
                       "strategy_of_neighbor_with_highest_payoff": best}
                assert prompt == LLMPDAgent._build_prompt(SimpleNamespace(mode=arm, action=own), obs)

    def test_baseline_payoff_matches_model(self, rs):
        assert rs.pd_payoff("COOPERATE", 5, rs.BASELINE_PAYOFFS, False, "baseline") == 15.0
        assert rs.pd_payoff("DEFECT", 3, rs.BASELINE_PAYOFFS, False, "baseline") == 20.0
        assert str(rs.pd_payoff("DEFECT", 0, rs.BASELINE_PAYOFFS, False, "baseline")) == "8.0"

    def test_every_variant_builds_for_its_arms(self, rs):
        arms = {"label_swap": ["calculator"], "no_beliefs": ["reasoner", "roleplayer"]}
        for variant in rs.VARIANTS:
            for arm in arms.get(variant, ["calculator", "reasoner", "roleplayer"]):
                prompt, _, _ = self._prompt(rs, arm, variant)
                base, _, _ = self._prompt(rs, arm, "baseline")
                assert (prompt == base) == (variant == "baseline")

    def test_arm_restrictions_fail_loudly(self, rs):
        with pytest.raises(AssertionError):
            rs.pd_variant("reasoner", "label_swap")
        with pytest.raises(AssertionError):
            rs.pd_variant("calculator", "no_beliefs")

    def test_swap_requires_exactly_one_anchor(self, rs):
        with pytest.raises(AssertionError):
            rs.swap("a b a", "a", "c")
        with pytest.raises(AssertionError):
            rs.swap("a b a", "z", "c")

    def test_rationale_first_order(self, rs):
        for arm in ["calculator", "reasoner", "roleplayer"]:
            prompt, _, _ = self._prompt(rs, arm, "rationale_first")
            keys = ["observed_state_summary", "short_rationale", '"action"', "confidence"]
            if arm != "calculator":
                keys.insert(1, "beliefs")
            pos = [prompt.index(k) for k in keys]
            assert pos == sorted(pos)
            assert prompt.rstrip().endswith('"confidence": <0.0 to 1.0>\n}')

    def test_label_swap(self, rs):
        prompt, s2c, pay = self._prompt(rs, "calculator", "label_swap", own="DEFECT", cc=3, best="COOPERATE")
        assert s2c == {"A": "DEFECT", "B": "COOPERATE"}
        assert pay == 20.0
        for line in ["- (B, B) → (3, 3)", "- (B, A) → (0, 5)", "- (A, B) → (5, 0)", "- (A, A) → (1, 1)",
                     "- Neighbors who chose A: 5", "- Neighbors who chose B: 3",
                     "highest payoff last round: B", "- Your action last round: A"]:
            assert line in prompt, line
        assert rs.parse('{"action": "B"}', "pd", "calculator", {"calculator": s2c}) == ("COOPERATE", False)
        assert rs.parse('{"action": "A"}', "pd", "calculator", {"calculator": s2c}) == ("DEFECT", False)
        assert rs.parse('{"action": "COOPERATE"}', "pd", "calculator", {"calculator": s2c}) == ("", True)

    def test_goal_flips(self, rs):
        goal = "Your goal is to maximize your"
        assert goal in self._prompt(rs, "calculator", "goal")[0]
        assert goal not in self._prompt(rs, "calculator", "baseline")[0]
        for arm in ["reasoner", "roleplayer"]:
            assert goal in self._prompt(rs, arm, "baseline")[0]
            assert goal not in self._prompt(rs, arm, "goal")[0]

    def test_no_beliefs(self, rs):
        for arm in ["reasoner", "roleplayer"]:
            prompt = self._prompt(rs, arm, "no_beliefs")[0]
            assert "beliefs" not in prompt and "risk_assessment" not in prompt
            assert prompt.count("{") == prompt.count("}") == 1

    def test_nowak_may(self, rs):
        t, s2c, pm, si = rs.pd_variant("calculator", "nowak_may")
        assert pm == {"CC": 1, "CD": 0, "DC": 1.85, "DD": 0} and si is True
        assert rs.pd_payoff("COOPERATE", 5, pm, si, "nowak_may") == 6.0   # 5 neighbours + own game
        assert rs.pd_payoff("DEFECT", 3, pm, si, "nowak_may") == 5.55     # 3 x 1.85, own game pays 0
        assert rs.pd_payoff("DEFECT", 0, pm, si, "nowak_may") == 0.0
        for arm in ["calculator", "reasoner", "roleplayer"]:
            prompt = self._prompt(rs, arm, "nowak_may")[0]
            assert prompt.count("1.85") == 2 and "5.55\n" in prompt
            assert " 5 " not in prompt and "(5," not in prompt and "them 5" not in prompt
        assert "one game against your own action" in self._prompt(rs, "reasoner", "nowak_may")[0]
        assert "domestic market" in self._prompt(rs, "roleplayer", "nowak_may")[0]

    def test_nowak_may_payoff_equals_model(self, rs):
        # the payoff printed in the prompt is the payoff the model computes with self_interaction
        m = PDGridModel(width=10, height=10, agent_type="classic", seed=123, self_interaction=True,
                        initial_cooperation_prob=0.9, payoff_matrix=dict(rs.NOWAK_MAY_PAYOFFS))
        for _ in range(3):
            m.step()
        m._compute_payoffs()
        for a in m.agents:
            cc = [n.action for n in m.grid.get_neighbors(a.pos, moore=True, include_center=False)].count("COOPERATE")
            assert rs.pd_payoff(a.action, cc, m.payoff_matrix, True, "nowak_may") == round(a.payoff, 2)
