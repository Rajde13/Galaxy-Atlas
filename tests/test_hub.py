"""Hub clean-up logic with a fake API (no network, no account)."""

from types import SimpleNamespace

from galaxy_atlas.hub import delete_old_versions


class FakeApi:
    def __init__(self):
        self.deleted = None

    def get_paths_info(self, repo_id, paths, repo_type):
        return [SimpleNamespace(lfs=SimpleNamespace(sha256="new"))]

    def list_lfs_files(self, repo_id, repo_type):
        f = lambda name, oid: SimpleNamespace(filename=name, file_oid=oid, oid=oid)  # noqa: E731
        return [
            f("run/latest.pt", "old1"),
            f("run/latest.pt", "new"),
            f("run/latest.pt", "old2"),
            f("other/latest.pt", "x"),
        ]

    def permanently_delete_lfs_files(self, repo_id, files, rewrite_history, repo_type):
        self.deleted = [x.file_oid for x in files]


def test_only_old_versions_of_this_run_are_deleted():
    api = FakeApi()
    assert delete_old_versions(api, "user/repo", "run/latest.pt") == 2
    assert api.deleted == ["old1", "old2"]  # current version and other runs untouched
