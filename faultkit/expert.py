import json
import sys
import urllib.request

FAULT_QUERY = {
    'fan': 'fan blade damage vibration airflow loss مروحة',
    'compressor': 'compressor efficiency degradation surge ضاغط',
    'turbine': 'turbine efficiency loss high temperature عنفة',
}
MIN_CONF = 0.6
NO_ANSWER = "I don't know"


def lookup(fault, conf, base_url='http://127.0.0.1:8000', timeout=10):
    if conf < MIN_CONF:
        return dict(fault=fault, confidence=conf, status='low_confidence', results=[], message=NO_ANSWER)
    body = json.dumps({'query': FAULT_QUERY[fault]}).encode()
    req = urllib.request.Request(base_url + '/api/search', data=body, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        res = json.load(r)
    status = 'cards' if res.get('results') else 'no_cards'
    return dict(fault=fault, confidence=conf, status=status, results=res.get('results', []),
                message=res.get('message', ''))


if __name__ == '__main__':
    print(json.dumps(lookup(sys.argv[1], float(sys.argv[2])), ensure_ascii=False, indent=1))
