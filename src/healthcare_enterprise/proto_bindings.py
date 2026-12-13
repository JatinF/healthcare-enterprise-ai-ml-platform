"""Genuine binary Protobuf message bindings mirroring proto/inference.proto and proto/retrieval.proto (Priority 1: items 7-8).

Compiled programmatically via google.protobuf.descriptor_pb2 so gRPC RPCs transmit true binary
Protobuf wire format (SerializeToString / FromString) with exact field numbers and types.
"""

from __future__ import annotations

from typing import Any

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

_POOL = descriptor_pool.Default()


def _add_field(
    msg: descriptor_pb2.DescriptorProto,
    name: str,
    number: int,
    field_type: int,
    label: int = descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL,
    type_name: str = "",
) -> None:
    f = msg.field.add()
    f.name = name
    f.number = number
    f.type = field_type
    f.label = label
    if type_name:
        f.type_name = type_name


def _has_msg(name: str) -> bool:
    try:
        _POOL.FindMessageTypeByName(name)
        return True
    except KeyError:
        return False


def _register_protos() -> dict[str, Any]:
    T = descriptor_pb2.FieldDescriptorProto
    if not _has_msg("healthcare.ai.inference.v1.PredictRequest"):
        inf_file = descriptor_pb2.FileDescriptorProto()
        inf_file.name = "inference.proto"
        inf_file.package = "healthcare.ai.inference.v1"
        inf_file.syntax = "proto3"

        preq = inf_file.message_type.add()
        preq.name = "PredictRequest"
        _add_field(preq, "model_id", 1, T.TYPE_STRING)
        _add_field(preq, "features", 2, T.TYPE_DOUBLE, T.LABEL_REPEATED)
        _add_field(preq, "correlation_id", 3, T.TYPE_STRING)

        presp = inf_file.message_type.add()
        presp.name = "PredictResponse"
        _add_field(presp, "status", 1, T.TYPE_STRING)
        _add_field(presp, "high_demand_probability", 2, T.TYPE_DOUBLE)
        _add_field(presp, "predicted_label", 3, T.TYPE_STRING)
        _add_field(presp, "model_version", 4, T.TYPE_STRING)
        _add_field(presp, "policy_version", 5, T.TYPE_STRING)
        _add_field(presp, "correlation_id", 6, T.TYPE_STRING)
        _POOL.Add(inf_file)

    if not _has_msg("healthcare.ai.retrieval.v1.RagQueryRequest"):
        ret_file = descriptor_pb2.FileDescriptorProto()
        ret_file.name = "retrieval.proto"
        ret_file.package = "healthcare.ai.retrieval.v1"
        ret_file.syntax = "proto3"

        rreq = ret_file.message_type.add()
        rreq.name = "RagQueryRequest"
        _add_field(rreq, "query", 1, T.TYPE_STRING)
        _add_field(rreq, "top_k", 2, T.TYPE_INT32)
        _add_field(rreq, "mode", 3, T.TYPE_STRING)
        _add_field(rreq, "min_groundedness", 4, T.TYPE_DOUBLE)
        _add_field(rreq, "correlation_id", 5, T.TYPE_STRING)

        cit = ret_file.message_type.add()
        cit.name = "Citation"
        _add_field(cit, "citation_id", 1, T.TYPE_STRING)
        _add_field(cit, "doc_id", 2, T.TYPE_STRING)
        _add_field(cit, "doc_version", 3, T.TYPE_STRING)
        _add_field(cit, "chunk_id", 4, T.TYPE_STRING)
        _add_field(cit, "score", 5, T.TYPE_DOUBLE)

        rresp = ret_file.message_type.add()
        rresp.name = "RagQueryResponse"
        _add_field(rresp, "status", 1, T.TYPE_STRING)
        _add_field(rresp, "answer", 2, T.TYPE_STRING)
        _add_field(rresp, "citations", 3, T.TYPE_MESSAGE, T.LABEL_REPEATED, ".healthcare.ai.retrieval.v1.Citation")
        _add_field(rresp, "groundedness_score", 4, T.TYPE_DOUBLE)
        _add_field(rresp, "policy_version", 5, T.TYPE_STRING)
        _add_field(rresp, "model_version", 6, T.TYPE_STRING)
        _add_field(rresp, "review_state", 7, T.TYPE_STRING)
        _add_field(rresp, "correlation_id", 8, T.TYPE_STRING)
        _POOL.Add(ret_file)

    return {
        "PredictRequest": message_factory.GetMessageClass(_POOL.FindMessageTypeByName("healthcare.ai.inference.v1.PredictRequest")),
        "PredictResponse": message_factory.GetMessageClass(_POOL.FindMessageTypeByName("healthcare.ai.inference.v1.PredictResponse")),
        "RagQueryRequest": message_factory.GetMessageClass(_POOL.FindMessageTypeByName("healthcare.ai.retrieval.v1.RagQueryRequest")),
        "Citation": message_factory.GetMessageClass(_POOL.FindMessageTypeByName("healthcare.ai.retrieval.v1.Citation")),
        "RagQueryResponse": message_factory.GetMessageClass(_POOL.FindMessageTypeByName("healthcare.ai.retrieval.v1.RagQueryResponse")),
    }


_CLASSES = _register_protos()
PredictRequestProto = _CLASSES["PredictRequest"]
PredictResponseProto = _CLASSES["PredictResponse"]
RagQueryRequestProto = _CLASSES["RagQueryRequest"]
CitationProto = _CLASSES["Citation"]
RagQueryResponseProto = _CLASSES["RagQueryResponse"]
