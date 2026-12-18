# Security Policy

## Supported versions

| version | supported |
| --- | --- |
| 0.1.x | ✅ current |
| < 0.1 | ❌ pre-release |

## Reporting a vulnerability

Please **do not** open a public issue for a security vulnerability.

Report it privately through GitHub's
[Security tab → Report a vulnerability](https://github.com/SKar-2007/detr-trt/security/advisories/new)
(advisory draft). Include:

* the affected component (`trt/builder.py`, `server.py`, an export path, ...),
* a minimal reproduction,
* impact (e.g. arbitrary file write via a crafted ONNX, path traversal in an
  uploaded image, unsafe deserialization of an `.engine` file).

You should receive an acknowledgement within a few days. Once a fix is merged we
will credit reporters who want to be named.

## Scope notes

* `detr-trt` deserializes TensorRT `.engine` files and parses ONNX graphs —
  both are **trusted-input** paths. Only load artifacts you built yourself or
  got from someone you trust.
* The FastAPI demo (`detr-trt serve`) is a development server. Do not expose it
  to the internet without putting authentication and TLS in front of it.
* Model weights are downloaded from Hugging Face / RF-DETR registries at
  export time; verify checksums if you deploy in a hardened environment.
