from cython.operator import dereference as deref
from libcpp.memory cimport shared_ptr
from libc.stdlib cimport malloc
from libc.stdlib cimport free
from libcpp cimport bool
import  graph
import  numpy as np
# import gc


cdef class py_ReplaySample:
    cdef shared_ptr[ReplaySample] inner_ReplaySample
    def __cinit__(self,int batch_size):
        self.inner_ReplaySample = shared_ptr[ReplaySample](new ReplaySample(batch_size))
    # def __dealloc__(self):
    #     if self.inner_ReplaySample != NULL:
    #         self.inner_ReplaySample.reset()
    #         gc.collect()
    @property
    def g_list(self):
        result = []
        for graphPtr in deref(self.inner_ReplaySample).g_list:
            result.append(self.G2P(deref(graphPtr)))
        return  result
    @property
    def g_dual_list(self):
        result = []
        for graphPtr in deref(self.inner_ReplaySample).g_dual_list:
            result.append(self.G2P(deref(graphPtr)))
        return  result
    @property
    def list_st_node(self):
        return deref(self.inner_ReplaySample).list_st_node
    @property
    def list_st_edge(self):
        return deref(self.inner_ReplaySample).list_st_edge
    @property
    def list_s_primes(self):
        return deref(self.inner_ReplaySample).list_s_primes
    @property
    def list_s_primes_edge(self):
        return deref(self.inner_ReplaySample).list_s_primes_edge
    @property
    def list_at(self):
        return deref(self.inner_ReplaySample).list_at
    @property
    def list_rt(self):
        return deref(self.inner_ReplaySample).list_rt
    @property
    def list_term(self):
        return deref(self.inner_ReplaySample).list_term

    cdef G2P(self,Graph graph1):
        num_nodes = graph1.num_nodes     #得到Graph对象的节点个数
        num_edges = graph1.num_edges    #得到Graph对象的连边个数
        edge_list = graph1.edge_list
        nodes_weight = graph1.nodes_weight
        total_communicability = graph1.total_communicability

        cint_edges_from = np.zeros([num_edges],dtype=np.int_)
        cint_edges_to = np.zeros([num_edges],dtype=np.int_)
        cdouble_nodes_weight = np.zeros([num_nodes],dtype=np.double)
        cdouble_edges_weight = np.zeros([num_edges], dtype=np.double)
        cint_degrees = np.zeros([num_nodes], dtype=np.int_)

        cdef int i
        for i in range(num_nodes):
            cdouble_nodes_weight[i] = nodes_weight[i]
        for i in range(num_edges):
            cint_edges_from[i]=edge_list[i].first
            cint_edges_to[i] =edge_list[i].second
        return graph.py_Graph(num_nodes,num_edges,cint_edges_from,cint_edges_to,cdouble_nodes_weight, total_communicability)


cdef class py_NStepReplayMem:
    cdef shared_ptr[NStepReplayMem] inner_NStepReplayMem
    cdef shared_ptr[Graph] inner_Graph
    cdef shared_ptr[Graph] inner_Graph_dual
    cdef shared_ptr[MvcEnv] inner_MvcEnv
    cdef shared_ptr[ReplaySample] inner_ReplaySample
    #__cinit__会在__init__之前被调用
    def __cinit__(self,int memory_size):
        '''默认构造函数，暂不调用Graph的默认构造函数，
        默认构造函数在栈上分配的内存读写速度比较快，
        但实际情况下网络的结构一旦变化就要重新在堆上创建对象，因此基本上栈上分配的内存不会被使用
        除非将类的实现文件重写，加入python的调用接口，否则无法避免在堆上创建对象'''
        #print('默认构造函数。')
        self.inner_NStepReplayMem = shared_ptr[NStepReplayMem](new NStepReplayMem(memory_size))
    # def __dealloc__(self):
    #     if self.inner_NStepReplayMem != NULL:
    #         self.inner_NStepReplayMem.reset()
    #         gc.collect()
    #     if self.inner_Graph != NULL:
    #         self.inner_Graph.reset()
    #         gc.collect()
    #     if self.inner_MvcEnv != NULL:
    #         self.inner_MvcEnv.reset()
    #         gc.collect()
    #     if self.inner_ReplaySample != NULL:
    #         self.inner_ReplaySample.reset()
    #         gc.collect()


    def Add(self,mvcenv,int nstep):
        self.inner_Graph =shared_ptr[Graph](new Graph())
        # g = self.GenNetwork(mvcenv.graph)
        g = mvcenv.graph
        deref(self.inner_Graph).num_nodes= g.num_nodes
        deref(self.inner_Graph).num_edges=g.num_edges
        deref(self.inner_Graph).edge_list=g.edge_list
        deref(self.inner_Graph).adj_list=g.adj_list
        deref(self.inner_Graph).nodes_weight=g.nodes_weight
        deref(self.inner_Graph).total_nodes_weight=g.total_nodes_weight
        deref(self.inner_Graph).total_communicability = g.total_communicability
        deref(self.inner_Graph).edge_map = g.edge_map

        self.inner_Graph_dual = shared_ptr[Graph](new Graph())
        g_dual = mvcenv.graph_dual
        deref(self.inner_Graph_dual).num_nodes= g_dual.num_nodes
        deref(self.inner_Graph_dual).num_edges=g_dual.num_edges
        deref(self.inner_Graph_dual).edge_list=g_dual.edge_list
        deref(self.inner_Graph_dual).adj_list=g_dual.adj_list
        deref(self.inner_Graph_dual).nodes_weight=g_dual.nodes_weight
        deref(self.inner_Graph_dual).total_nodes_weight=g_dual.total_nodes_weight
        deref(self.inner_Graph_dual).total_communicability = g_dual.total_communicability
        deref(self.inner_Graph_dual).edge_map = g_dual.edge_map

        self.inner_MvcEnv = shared_ptr[MvcEnv](new MvcEnv(mvcenv.norm))
        deref(self.inner_MvcEnv).norm = mvcenv.norm
        deref(self.inner_MvcEnv).graph = self.inner_Graph
        deref(self.inner_MvcEnv).graph_dual = self.inner_Graph_dual
        deref(self.inner_MvcEnv).state_seq = mvcenv.state_seq
        deref(self.inner_MvcEnv).act_seq = mvcenv.act_seq
        deref(self.inner_MvcEnv).action_list = mvcenv.action_list
        deref(self.inner_MvcEnv).reward_seq = mvcenv.reward_seq
        deref(self.inner_MvcEnv).sum_rewards = mvcenv.sum_rewards
        deref(self.inner_MvcEnv).numCoveredEdges = mvcenv.numCoveredEdges
        deref(self.inner_MvcEnv).covered_set = mvcenv.covered_set
        deref(self.inner_MvcEnv).edge_covered_set = mvcenv.edge_covered_set
        deref(self.inner_MvcEnv).avail_list = mvcenv.avail_list
        deref(self.inner_NStepReplayMem).Add(self.inner_MvcEnv,nstep)

    def Sampling(self,int batch_size):
        # self.inner_ReplaySample = shared_ptr[ReplaySample](new ReplaySample(batch_size))
        self.inner_ReplaySample =  deref(self.inner_NStepReplayMem).Sampling(batch_size)
        result = py_ReplaySample(batch_size)
        result.inner_ReplaySample = self.inner_ReplaySample
        return result

    @property
    def graphs(self):
        result = []
        for graphPtr in deref(self.inner_NStepReplayMem).graphs:
            result.append(self.G2P(deref(graphPtr)))
        return  result
    @property
    def graphs_dual(self):
        result = []
        for graphPtr in deref(self.inner_NStepReplayMem).graphs_dual:
            result.append(self.G2P(deref(graphPtr)))
        return  result
    @property
    def actions(self):
        return deref(self.inner_NStepReplayMem).actions
    @property
    def rewards(self):
        return deref(self.inner_NStepReplayMem).rewards
    @property
    def states_node(self):
        return deref(self.inner_NStepReplayMem).states_node
    @property
    def states_edge(self):
        return deref(self.inner_NStepReplayMem).states_edge
    @property
    def s_primes(self):
        return deref(self.inner_NStepReplayMem).s_primes
    @property
    def terminals(self):
        return deref(self.inner_NStepReplayMem).terminals
    @property
    def current(self):
        return deref(self.inner_NStepReplayMem).current
    @property
    def count(self):
        return deref(self.inner_NStepReplayMem).count
    @property
    def memory_size(self):
        return deref(self.inner_NStepReplayMem).memory_size
    cdef G2P(self,Graph graph1):
        num_nodes = graph1.num_nodes     #得到Graph对象的节点个数
        num_edges = graph1.num_edges    #得到Graph对象的连边个数
        edge_list = graph1.edge_list
        nodes_weight = graph1.nodes_weight
        total_communicability = graph1.total_communicability

        cint_edges_from = np.zeros([num_edges],dtype=np.int_)
        cint_edges_to = np.zeros([num_edges],dtype=np.int_)
        cdouble_nodes_weight = np.zeros([num_nodes],dtype=np.double)

        for i in range(num_nodes):
            cdouble_nodes_weight[i] = nodes_weight[i]
        for i in range(num_edges):
            cint_edges_from[i]=edge_list[i].first
            cint_edges_to[i] =edge_list[i].second
            # cdoube_edges_weight = edges_weight[i]
        return graph.py_Graph(num_nodes,num_edges,cint_edges_from,cint_edges_to,cdouble_nodes_weight, total_communicability)

    def GenNetwork(self, g):    #networkx2four
        nodes = g.nodes()
        edges = g.edges()
        weights = []
        for node in nodes:
            weights.append(g.node[node]['weight'])
        if len(edges) > 0:
            a, b = zip(*edges)
            A = np.array(a)
            B = np.array(b)
            W = np.array(weights)
        else:
            A = np.array([0])
            B = np.array([0])
            W = np.array([0])
        return graph.py_Graph(len(nodes), len(edges), A, B, W)
