"""One-off: re-point __main__.FoldArtifacts in the saved bundle to src.models.FoldArtifacts."""
import pickle
import shutil

import joblib
import joblib.numpy_pickle as jnp

PATH = "artifacts/model_bundle.joblib"


class Fix(jnp.NumpyUnpickler):
    def find_class(self, module, name):
        if module == "__main__" and name == "FoldArtifacts":
            module = "src.models"
        return super().find_class(module, name)


jnp.NumpyUnpickler = Fix
shutil.copy(PATH, "scratch/model_bundle_main_ref.joblib.bak")
bundle = joblib.load(PATH)
joblib.dump(bundle, PATH, compress=3)
print("repaired", type(bundle["folds"][0]))
