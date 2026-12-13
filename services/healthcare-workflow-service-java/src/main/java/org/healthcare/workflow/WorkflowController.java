package org.healthcare.workflow;

import java.util.Map;
import java.util.UUID;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

@RestController
@RequestMapping("/api/v1/workflows")
public class WorkflowController {

    @GetMapping("/health")
    public Map<String, Object> health() {
        return Map.of("status", "ready", "service", "healthcare-workflow-service-java");
    }

    @PostMapping("/fhir-intake")
    public ResponseEntity<Map<String, Object>> intakeFhir(
            @RequestHeader(value = "X-Tenant-Id", required = true) String tenantId,
            @RequestBody Map<String, Object> bundle) {
        if (!"Bundle".equals(bundle.get("resourceType"))) {
            return ResponseEntity.unprocessableEntity().body(
                Map.of("error", "resourceType must be Bundle", "correlation_id", UUID.randomUUID().toString())
            );
        }
        return ResponseEntity.ok(Map.of(
            "status", "accepted",
            "tenant_id", tenantId,
            "bundle_id", bundle.getOrDefault("id", "unknown"),
            "correlation_id", UUID.randomUUID().toString()
        ));
    }
}
