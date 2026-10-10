"""A meeting scheduled as a draft stays private until the organizer confirms it."""


def test_draft_is_hidden_from_invitees_until_confirmed(api_client, member_client):
    draft = member_client.post('/api/sessions', json={
        'title': 'Draft', 'draft': True, 'invitees': ['other@example.ae'],
    }).json()
    assert draft['confirmed'] is False
    api_client.post('/api/users', json={'account': 'other@example.ae', 'name': 'Other',
                                        'password': 'other-password', 'is_admin': False})
    from fastapi.testclient import TestClient

    from full_sight.web.app import app
    with TestClient(app) as other:
        token = other.post('/api/auth/login', json={'account': 'other@example.ae',
                                                     'password': 'other-password'}).json()['token']
        other.headers['Authorization'] = f'Bearer {token}'
        assert other.get(f"/api/sessions/{draft['id']}").status_code == 403
        assert all(m['id'] != draft['id'] for m in other.get('/api/sessions').json())

        assert member_client.post(f"/api/sessions/{draft['id']}/join").status_code == 409
        confirmed = member_client.post(f"/api/sessions/{draft['id']}/confirm").json()
        assert confirmed['confirmed'] is True
        assert other.get(f"/api/sessions/{draft['id']}").status_code == 200


def test_confirm_approves_the_reviewed_agenda(member_client):
    from full_sight.types import AgendaItem
    from full_sight.web.app import manager

    draft = member_client.post('/api/sessions', json={'title': 'With agenda', 'draft': True}).json()
    session = manager.get(draft['id'])
    session.agenda = [AgendaItem(id='ag1', title_ar='بند', title_en='Item')]
    member_client.patch(f"/api/sessions/{draft['id']}/agenda/ag1", json={'title_en': 'Edited item'})
    out = member_client.post(f"/api/sessions/{draft['id']}/confirm").json()
    assert out['agenda_status'] == 'approved'
    assert out['agenda'][0]['title_en'] == 'Edited item'


def test_discarded_draft_disappears_and_old_meetings_stay_confirmed(member_client):
    draft = member_client.post('/api/sessions', json={'title': 'Discard me', 'draft': True}).json()
    member_client.post(f"/api/sessions/{draft['id']}/cancel")
    assert all(m['id'] != draft['id'] for m in member_client.get('/api/sessions').json())
    normal = member_client.post('/api/sessions', json={'title': 'Normal'}).json()
    assert normal['confirmed'] is True


def _draft_with_agenda(member_client):
    from full_sight.types import AgendaItem, ExtractedDocument, Passage
    from full_sight.web.app import manager

    draft = member_client.post('/api/sessions', json={'title': 'Agenda edits', 'draft': True}).json()
    session = manager.get(draft['id'])
    session.documents = [ExtractedDocument(filename='brief.txt', path='brief.txt', units=[
        Passage(id='brief:1', text='Budget and timeline.', source='brief.txt', locator='p. 1')])]
    session.agenda = [AgendaItem(id='ag1', title_ar='الميزانية', title_en='Budget'),
                      AgendaItem(id='ag2', title_ar='الجدول', title_en='Timeline')]
    return draft['id'], session


def test_organizer_removes_an_agenda_item(member_client):
    sid, _ = _draft_with_agenda(member_client)
    out = member_client.delete(f'/api/sessions/{sid}/agenda/ag1').json()
    assert [a['id'] for a in out['agenda']] == ['ag2']
    assert member_client.delete(f'/api/sessions/{sid}/agenda/missing').status_code == 404


def test_rewrite_replaces_agenda_and_failure_keeps_it(member_client, monkeypatch):
    from full_sight.session import meeting
    from full_sight.types import AgendaItem

    sid, session = _draft_with_agenda(member_client)
    monkeypatch.setattr(session, 'ensure_index', lambda: None)
    seen = {}

    def fake(store, current, instruction, **kw):
        seen['instruction'], seen['current'] = instruction, [a.title_en for a in current]
        return [AgendaItem(id='ag9', title_ar='المخاطر', title_en='Delivery risks')]
    monkeypatch.setattr(meeting.llm_tasks, 'rewrite_agenda', fake)
    assert member_client.post(f'/api/sessions/{sid}/agenda/rewrite', json={'instruction': ''}).status_code == 400
    out = member_client.post(f'/api/sessions/{sid}/agenda/rewrite', json={'instruction': 'focus on risks'}).json()
    assert [a['title_en'] for a in out['agenda']] == ['Delivery risks']
    assert seen == {'instruction': 'focus on risks', 'current': ['Budget', 'Timeline']}

    monkeypatch.setattr(meeting.llm_tasks, 'rewrite_agenda', lambda *a, **k: [])
    assert member_client.post(f'/api/sessions/{sid}/agenda/rewrite', json={'instruction': 'x'}).status_code == 502
    assert [a.title_en for a in session.agenda] == ['Delivery risks']
