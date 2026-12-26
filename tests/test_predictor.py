import logging
import warnings

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from src.config import SUBTYPES
from src.models import model_loader
from src.models.model_loader import (
    _load_lgb_models,
    _load_rf_models,
    _load_scaler,
    _load_xgb_models,
    clear_model_caches,
)
from src.predictor import _ensemble_predict, predict


class TestEnsemblePredict:
    def test_single_model(self):
        rng = np.random.default_rng(42)
        model = Ridge(alpha=1.0)
        x_train = rng.random((20, 5))
        y_train = rng.random(20)
        model.fit(x_train, y_train)
        x = rng.random(5)
        mean, std, low, high = _ensemble_predict([model], x)
        assert isinstance(mean, float)
        assert std >= 0.0
        assert low <= mean <= high


class TestModelLoaderContract:
    def test_legacy_stack_loader_removed_and_rf_loader_present(self):
        import src.predictor as predictor_mod

        assert hasattr(model_loader, "_load_rf_models")
        assert not hasattr(model_loader, "_load_stack_models")
        assert not hasattr(predictor_mod, "_load_stack_models")

    def test_production_models_and_scaler_load_without_warnings(self, caplog):
        clear_model_caches()
        with caplog.at_level(logging.WARNING):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                xgb_models = _load_xgb_models()
                lgb_models = _load_lgb_models()
                rf_models = _load_rf_models()
                scaler = _load_scaler("precise")

        assert len(caught) == 0, f"Unexpected warnings during model loading: {[str(w.message) for w in caught]}"
        warn_logs = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warn_logs) == 0, f"Unexpected warning logs: {[r.getMessage() for r in warn_logs]}"

        assert set(xgb_models.keys()) == set(SUBTYPES)
        assert set(lgb_models.keys()) == set(SUBTYPES)
        assert set(rf_models.keys()) == set(SUBTYPES)
        assert hasattr(scaler, "transform")
        for st in SUBTYPES:
            st_scaler = _load_scaler("precise", subtype=st)
            assert hasattr(st_scaler, "transform")


class TestPredictContract:
    def test_predict_returns_v3_consensus_and_honest_candidate_fields(self):
        result = predict("Nc1nc(NCCc2ccc(O)cc2)nc2nc(-c3ccco3)nn12")
        assert result["api_schema_version"] == "3.0.0"
        assert result["decision_grade_cells_count"] == 0
        assert result["prediction_source"] == "ml_consensus"
        assert "source" not in result
        assert "activation_probability" not in result["functional_efficacy"]

        for model_key in ("Ridge", "XGBoost", "LightGBM", "Consensus"):
            assert model_key in result["predictions"]
        assert "RandomForest" not in result["predictions"]

        for st in SUBTYPES:
            pred = result["predictions"]["Consensus"][st]
            iv = result["intervals"]["Consensus"][st]
            assert np.isfinite(pred)
            assert iv["lower"] <= pred <= iv["upper"]
            assert iv["width"] >= 0.0
            cell = result["binding_cells"][st]
            assert cell["readiness_tier"] == "experimental_not_decision_grade"
            assert "RandomForest" in cell["zero_weight_models"]

        ec = result["functional_endpoints"]["functional_ec50"]
        ic = result["functional_endpoints"]["functional_ic50"]
        assert "direction unverified" in ec["endpoint_label"].lower()
        assert "direction unverified" in ic["endpoint_label"].lower()
        assert ec["cells"]["A2B"]["abstained"] is True
        assert ec["cells"]["A2B"]["excluded_from_ranking"] is True
        assert ec["cells"]["A2B"]["prediction"] is None

    def test_invalid_smiles_raises(self):
        with pytest.raises(ValueError, match="Invalid SMILES"):
            predict("INVALID_SMILES_XYZ")

    def test_tautomer_representation_invariance(self):
        from src.chem_utils import standardize_structure
        from src.presets import PRESETS

        for name in ("IB-MECA (CF101)", "PSB-603"):
            std = standardize_structure(PRESETS[name]["smiles"])
            assert std is not None
            p_canon = predict(std["canonical_smiles"])
            p_entity = predict(std["entity_id"])
            assert p_canon["featurized_smiles"] == std["entity_id"]
            assert p_entity["featurized_smiles"] == std["entity_id"]
            for st in SUBTYPES:
                assert p_canon["predictions"]["Consensus"][st] == pytest.approx(
                    p_entity["predictions"]["Consensus"][st], abs=1e-6
                )
                assert p_canon["applicability_domain_by_subtype"][st]["tanimoto_max"] == pytest.approx(
                    p_entity["applicability_domain_by_subtype"][st]["tanimoto_max"], abs=1e-6
                )
