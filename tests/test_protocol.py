import pytest
from gencat.env import parse_action,ProtocolError
@pytest.mark.parametrize('raw',['{}','[]','bad','{"action":"STOP","scores":{"D":NaN,"A":0,"S":0}}','{"action":"STOP","scores":{"D":2,"A":0,"S":0}}','{"action":"ASK","item_id":"Q001","extra":1}','{"action":"ASK","action":"STOP"}'])
def test_invalid(raw):
    with pytest.raises(ProtocolError): parse_action(raw)

def test_valid():
    assert parse_action('{"action":"ASK","item_id":"Q013"}')['item_id']=='Q013'
