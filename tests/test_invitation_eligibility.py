from full_sight.directory.users import DEFAULT_ADMIN_ACCOUNT


def test_invitation_directory_excludes_admins_but_management_keeps_them(api_client, member_client):
    users = member_client.get('/api/users?invitable=true').json()
    assert users and all(not u['is_admin'] for u in users)
    assert any(u['is_admin'] for u in api_client.get('/api/users').json())


def test_admin_cannot_be_added_directly_or_through_setup(api_client, member_client):
    response = member_client.post('/api/sessions', json={'invitees': [DEFAULT_ADMIN_ACCOUNT.upper()]})
    assert response.status_code == 400
    session = member_client.post('/api/sessions', json={'title': 'Original'}).json()
    response = member_client.patch(f"/api/sessions/{session['id']}", json={
        'title': 'Changed', 'invitees': [DEFAULT_ADMIN_ACCOUNT],
    })
    assert response.status_code == 400
    assert member_client.get(f"/api/sessions/{session['id']}").json()['title'] == 'Original'


def test_admin_cannot_be_added_to_a_team(api_client, member_client):
    response = member_client.post('/api/teams', json={
        'name': 'With admin', 'members': [DEFAULT_ADMIN_ACCOUNT.upper(), 'member@example.ae'],
    })
    assert response.status_code == 400
    assert all(t['name'] != 'With admin' for t in member_client.get('/api/teams').json())
    team = member_client.post('/api/teams', json={'name': 'Members', 'members': ['member@example.ae']}).json()
    response = api_client.put(f"/api/teams/{team['id']}/members", json={'members': [DEFAULT_ADMIN_ACCOUNT]})
    assert response.status_code == 400
    assert api_client.get('/api/teams').json()[0]['member_accounts'] == ['member@example.ae']


def test_team_invitation_skips_administrators(api_client, member_client):
    # Teams created before admins were rejected may still contain one.
    from full_sight.directory.teams import teams
    team = teams.create('Mixed roles', member_accounts=[DEFAULT_ADMIN_ACCOUNT, 'member@example.ae']).to_dict()
    response = member_client.post('/api/sessions', json={'team_id': team['id']})
    assert response.status_code == 200
    assert response.json()['invitees'] == ['member@example.ae']
