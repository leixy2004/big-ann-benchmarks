from neurips23.congestion.base import BaseCongestionDropANN
from neurips23.streaming.gammafresh.gammafresh import gammafresh as gammafresh_streaming


class gammafresh(BaseCongestionDropANN):
    def __init__(self, metric, index_params):
        super().__init__([gammafresh_streaming(metric, index_params)], metric, index_params)
        self.metric = metric
        self.name = "gammafresh"

    def set_query_arguments(self, query_args):
        self.workers[0].my_index_algo.set_query_arguments(query_args)
