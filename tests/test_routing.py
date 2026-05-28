from app.services.query_router import QueryRouter


def test_query_router_sends_slot_questions_to_vision() -> None:
    route = QueryRouter().route("Which slot is occupied near camera 2?")

    assert route.name == "vision"
    assert route.confidence > 0.5
