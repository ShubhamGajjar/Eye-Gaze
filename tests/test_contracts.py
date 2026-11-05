import pytest
from pydantic import ValidationError

from pogbench.contracts import Consent, Participant, SessionMeta
from pogbench.contracts.session import check_consent


def test_meta_roundtrip(sim_root):
    text = (sim_root / "meta.json").read_text()
    meta = SessionMeta.model_validate_json(text)
    again = SessionMeta.model_validate_json(meta.model_dump_json())
    assert again == meta
    assert meta.screen.width_mm == pytest.approx(meta.screen.width_css / meta.screen.px_per_mm)


def test_participant_id_rejects_names_with_spaces():
    with pytest.raises(ValidationError):
        Participant(participant_id="Jane Doe", age_group="adult")


def test_consent_required():
    with pytest.raises(ValueError, match="consent"):
        check_consent(Participant(participant_id="P1", age_group="adult"),
                      Consent(recording=False, obtained_by="op"))


@pytest.mark.parametrize("age", ["teen", "child", "young_child"])
def test_minors_need_guardian_and_assent_and_never_public(age):
    p = Participant(participant_id="C1", age_group=age)
    with pytest.raises(ValueError, match="guardian"):
        check_consent(p, Consent(recording=True, obtained_by="op"))
    with pytest.raises(ValueError, match="assent"):
        check_consent(p, Consent(recording=True, guardian_consent=True, obtained_by="op"))
    with pytest.raises(ValueError, match="publicly"):
        check_consent(p, Consent(recording=True, guardian_consent=True, child_assent=True,
                                 share="public", obtained_by="op"))
    check_consent(p, Consent(recording=True, guardian_consent=True, child_assent=True,
                             share="private_kaggle", obtained_by="op"))


def test_head_check_phase_is_never_a_label():
    from pogbench.contracts.tables import EVENT_TYPES, PHASES, TARGET_PHASES

    assert "head_check" in PHASES and "head_check" not in TARGET_PHASES
    assert {"head_reference", "head_check"} <= EVENT_TYPES
