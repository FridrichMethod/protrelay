# ColabFold ticket and local A3M driver

Bind a Python 3.11 or newer interpreter. The shipped driver uses the standard
library and POSIX file locks. Set native.msa_cache to an attempt-independent
directory for reusable search journals. For local fixtures or supplied A3Ms
the service and model archives are unnecessary.

An external search request specifies search=true, mode, server_url and the
declared db_revision. Optional credentials are read through msa_auth environment
variable names. The service operator controls availability, permissions and
database revisions. Receipts preserve the declared database value and the
downloaded response digest. Install the CPU wheel into the coordinator.
