package healthcare.platform.authz

default allow := false

# Allow only when tenant matches, action is in actor scopes, and PHI never leaves local providers
allow if {
    tenant_matches
    scope_allowed
    provider_policy_satisfied
    tool_allowed
}

tenant_matches if {
    not input.resource_tenant
}

tenant_matches if {
    input.resource_tenant == input.actor.tenant_id
}

scope_allowed if {
    some scope in input.actor.scopes
    scope == input.action
}

provider_policy_satisfied if {
    input.requested_provider == "local"
}

provider_policy_satisfied if {
    input.requested_provider != "local"
    input.allow_external_providers == true
    input.contains_protected_data == false
}

approved_tools := {"fhir.read", "rag.retrieve", "ml.predict", "doc.summarize"}

tool_allowed if {
    not input.tool_name
}

tool_allowed if {
    input.tool_name in approved_tools
}
