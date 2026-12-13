package org.healthcare.sdk;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;

/**
 * Functional Java 21 HTTP client SDK for the Healthcare Enterprise AI/ML Platform Gateway.
 */
public class HealthcarePlatformClient {
    private final String baseUrl;
    private final String bearerToken;
    private final HttpClient httpClient;

    public HealthcarePlatformClient(String baseUrl, String bearerToken) {
        this.baseUrl = baseUrl.endsWith("/") ? baseUrl.substring(0, baseUrl.length() - 1) : baseUrl;
        this.bearerToken = bearerToken;
        this.httpClient = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(10)).build();
    }

    public String healthReady() throws IOException, InterruptedException {
        HttpRequest req = HttpRequest.newBuilder()
            .uri(URI.create(baseUrl + "/health/ready"))
            .GET()
            .build();
        HttpResponse<String> resp = httpClient.send(req, HttpResponse.BodyHandlers.ofString());
        if (resp.statusCode() >= 400) {
            throw new IOException("Gateway health check failed: HTTP " + resp.statusCode());
        }
        return resp.body();
    }

    public String ragQuery(String query, int topK, String mode) throws IOException, InterruptedException {
        String body = String.format("{\"query\":\"%s\",\"top_k\":%d,\"mode\":\"%s\"}",
            query.replace("\"", "\\\""), topK, mode);
        return postJson("/v1/rag/query", body);
    }

    public String listModels() throws IOException, InterruptedException {
        HttpRequest req = HttpRequest.newBuilder()
            .uri(URI.create(baseUrl + "/v1/models"))
            .header("Authorization", "Bearer " + bearerToken)
            .GET()
            .build();
        HttpResponse<String> resp = httpClient.send(req, HttpResponse.BodyHandlers.ofString());
        if (resp.statusCode() >= 400) {
            throw new IOException("Gateway /v1/models failed: HTTP " + resp.statusCode());
        }
        return resp.body();
    }

    private String postJson(String path, String jsonBody) throws IOException, InterruptedException {
        HttpRequest req = HttpRequest.newBuilder()
            .uri(URI.create(baseUrl + path))
            .header("Authorization", "Bearer " + bearerToken)
            .header("Content-Type", "application/json")
            .POST(HttpRequest.BodyPublishers.ofString(jsonBody))
            .build();
        HttpResponse<String> resp = httpClient.send(req, HttpResponse.BodyHandlers.ofString());
        if (resp.statusCode() >= 400) {
            throw new IOException("Gateway " + path + " failed: HTTP " + resp.statusCode());
        }
        return resp.body();
    }
}
