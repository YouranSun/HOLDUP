
_CLUSTERING_FACTORIES = {}

def register_clustering(name):
    def wrapper(fn):
        _CLUSTERING_FACTORIES[name] = fn
        return fn
    return wrapper

def get_clustering(name):
    if name not in _CLUSTERING_FACTORIES:
        raise ValueError(f"Unknown clustering method: {name}")
    return _CLUSTERING_FACTORIES[name]