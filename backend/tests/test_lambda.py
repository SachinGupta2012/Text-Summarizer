"""AWS Lambda adapter contract tests."""

from typing import Any

from summarizer_api.lambda_handler import handler


class LambdaContext:
    """Minimal Lambda context accepted by Mangum during contract tests."""

    function_name = "docusense-test"
    function_version = "$LATEST"
    invoked_function_arn = "arn:aws:lambda:ap-south-1:000000000000:function:test"
    memory_limit_in_mb = "2048"
    aws_request_id = "test-request"
    log_group_name = "/aws/lambda/docusense-test"
    log_stream_name = "test"

    def get_remaining_time_in_millis(self) -> int:
        return 300_000


def _function_url_event(
    path: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    request_headers = {
        "accept": "application/json",
        "host": "example.lambda-url.ap-south-1.on.aws",
        "user-agent": "pytest",
        "x-forwarded-for": "127.0.0.1",
        "x-forwarded-port": "443",
        "x-forwarded-proto": "https",
    }
    request_headers.update(headers or {})
    return {
        "version": "2.0",
        "routeKey": "$default",
        "rawPath": path,
        "rawQueryString": "",
        "headers": request_headers,
        "requestContext": {
            "accountId": "anonymous",
            "apiId": "example",
            "domainName": "example.lambda-url.ap-south-1.on.aws",
            "domainPrefix": "example",
            "http": {
                "method": method,
                "path": path,
                "protocol": "HTTP/1.1",
                "sourceIp": "127.0.0.1",
                "userAgent": "pytest",
            },
            "requestId": "test-request",
            "routeKey": "$default",
            "stage": "$default",
            "time": "10/Dec/2026:00:00:00 +0000",
            "timeEpoch": 1_796_860_800_000,
        },
        "isBase64Encoded": False,
    }


def test_lambda_function_url_serves_health_check() -> None:
    response = handler(_function_url_event("/health/ready"), LambdaContext())

    assert response["statusCode"] == 200
    assert '"status":"healthy"' in response["body"]


def test_lambda_function_url_serves_cors_preflight() -> None:
    response = handler(
        _function_url_event(
            "/v1/summaries",
            method="OPTIONS",
            headers={
                "origin": "http://localhost:3000",
                "access-control-request-method": "POST",
                "access-control-request-headers": "content-type",
            },
        ),
        LambdaContext(),
    )

    assert response["statusCode"] == 200
    assert response["headers"]["access-control-allow-origin"] == "http://localhost:3000"
    assert "POST" in response["headers"]["access-control-allow-methods"]
