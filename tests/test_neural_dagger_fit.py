import importlib.util
from pathlib import Path

import numpy as np
import torch

from embodied_project.strategies.neural_contact.model import ContactActor


script=Path(__file__).resolve().parents[1]/"examples/fit_neural_dagger.py"
spec=importlib.util.spec_from_file_location("fit_neural_dagger",script)
dagger=importlib.util.module_from_spec(spec)
spec.loader.exec_module(dagger)


def test_dagger_fit_balances_source_draws_and_reports_only_distinct_heldout_sets():
    torch.set_num_threads(1)
    rng=np.random.default_rng(4)
    def group(n):
        return dict(obs=rng.normal(size=(n,4,48)).astype(np.float32),actions=rng.uniform(-.2,.2,size=(n,6)).astype(np.float32))
    data={name:{"train":group(258 if name=="real" else 12),"validation":group(5)}
          for name in ("real","original_sim","dagger")}
    result=dagger.train(ContactActor(),data,"cpu",1,419)
    assert result["sampled_training_ticks"]=={"real":258,"original_sim":129,"dagger":129}
    assert set(result["validation"])==data.keys()
    for row in result["epochs"]:
        scores=row["validation_normalized_mae"]
        assert row["weighted_validation"]==sum(dagger.SOURCE_WEIGHTS[k]*v for k,v in scores.items())
