package org.healthcare.workflow;

import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.WebMvcTest;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;

@WebMvcTest(WorkflowController.class)
class WorkflowControllerTest {

    @Autowired
    private MockMvc mockMvc;

    @Test
    void healthEndpointReturnsReady() throws Exception {
        mockMvc.perform(get("/api/v1/workflows/health"))
            .andExpect(status().isOk())
            .andExpect(jsonPath("$.status").value("ready"));
    }

    @Test
    void invalidFhirBundleIsRejected() throws Exception {
        mockMvc.perform(post("/api/v1/workflows/fhir-intake")
                .header("X-Tenant-Id", "SYN-TENANT-NORTHBRIDGE")
                .contentType(MediaType.APPLICATION_JSON)
                .content("{\"resourceType\":\"Invalid\"}"))
            .andExpect(status().isUnprocessableEntity());
    }
}
