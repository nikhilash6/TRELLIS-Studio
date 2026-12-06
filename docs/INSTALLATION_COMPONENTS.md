# Installation, components and model terms

Open **Components** from Studio to inspect the shared installation. The same
installed runtimes serve Desktop and Server workspaces. In Server, changing
installation or experimental settings requires an administrator account.

## Reading the states

Component availability, the last guided installation attempt, recorded licence
consent and local GPU qualification are separate facts. A stale failed or deferred
attempt must not hide a currently functioning runtime. Conversely, an old ready
record or a model file alone does not prove that dependencies work or that the
user accepted its model terms.

**Check again** refreshes the lightweight inventory. It does not import model
weights, perform GPU inference, download files or rewrite consent. Full pinned
file verification stays in the guided repair flow. An unrecorded historical
consent is shown as unknown; it is never reconstructed from downloaded weights.

## Install, resume or repair

On the Windows host, the panel hands off to the native component review flow.
Review the listed model terms there and explicitly confirm them before installing
restricted components. Typing `accept`, `ACCEPT`, or the same word with surrounding
whitespace is accepted; other input does not imply consent. Existing consent
records are reused only when they match the current notice.

The host must be idle before changes begin. Preparing the native review does not
stop Studio or its Server automatically. Follow its instructions to close the
running application using the tray controls. A remote browser receives host-side
instructions; it cannot start an interactive installation on another computer.
The selected component is checked first, even if an earlier attempt failed. If
that verification succeeds, the installer need not repeat its installation.

## Download feedback

Pinned downloads report the current asset, received bytes, a known total when
available, observed transfer speed, estimated time remaining, retries and resumed
transfers. An unknown total or speed has no invented ETA. A transfer with no new
data for ten seconds reports **Waiting for data**, and resumes normal feedback
when more bytes arrive. Existing Range resume, TLS validation, size checks and
SHA-256 checks remain active.

The Windows certificate fallback first downloads to a private response file.
Until its HTTP headers are validated, the panel reports transport bytes without
an estimated total or a claim that Range was honoured. The verified response is
then reconciled with any saved partial data. Download completion enters
**Verifying**; it does not mark the entire component installation complete.
Other installation steps, such as dependency setup, have no fabricated progress
percentage. Download feedback contains no source URL, token or proxy settings.

## Experimental workflows

Required runtimes, local engine checks and component terms remain mandatory.
A missing full GPU qualification can instead be an informed experimental choice
by the Desktop owner or Server administrator. **Enable experimental** does not
run a generation, download anything or create a passed GPU receipt. The choice
can be disabled and is specific to the workflow, backend, view mode and current
default recipe. Existing qualified combinations continue to work normally.
Experimental availability does not guarantee sufficient memory or visual quality.

## Removing Studio

Windows uninstall removes the program and shortcuts, while preserving models,
Python environments, caches, configuration and user work. The final page makes
this retention explicit and offers an optional way to open the remaining folder;
it never silently deletes it. A connected external MCP client may own a bridge
session even after Studio's window closes. Disconnect that client before retrying
uninstall. Studio must not kill another client's process merely because it uses
the same bridge script.
