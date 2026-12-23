from pathlib import Path
import pytest
from gencat.data import Dataset,prepare

def test_real_splits_reproducible(tmp_path):
    raw=Path('data/raw/DASS_data.zip')
    if not raw.exists(): pytest.skip('real source not downloaded')
    prepare(raw,tmp_path/'a'); prepare(raw,tmp_path/'b')
    a=Dataset(tmp_path/'a'); b=Dataset(tmp_path/'b')
    assert a.splits==b.splits
    assert a.manifest['retained']>1000
    assert a.train_stats==b.train_stats
