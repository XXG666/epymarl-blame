# code adapted from https://github.com/wendelinboehmer/dcg
import torch as th
import torch.nn as nn
import torch.nn.functional as F


class RNNAgent(nn.Module):
    def __init__(self, input_shape, args):
        super(RNNAgent, self).__init__()
        self.args = args

        self.fc1 = nn.Linear(input_shape, args.hidden_dim)
        if self.args.use_rnn:
            self.rnn = nn.GRUCell(args.hidden_dim, args.hidden_dim)
        else:
            self.rnn = nn.Linear(args.hidden_dim, args.hidden_dim)
        self.fc2 = nn.Linear(args.hidden_dim, args.n_actions)  # the Q head, exactly as in plain QMIX

        # Output per step: [ Q (n_actions) | whether (1) | who (n_agents) ]
        # The two blame sub-heads have a GRU of their own, the blame GRU, with a hidden state of its own.
        # At every step it reads two things side by side: its own view of the observation, through a
        # layer of its own (blame_fc1), and the agent's hidden state h.
        #
        #   observation -> fc1 -> GRU -> h -> fc2 -> Q
        #        |                       |
        #        v                       v
        #    blame_fc1 ------------> blame GRU -> h_blame -> whether, who
        #
        # The setting blame_detach says how h reaches the blame GRU:
        #   False  h itself: the losses of the sub-heads also train fc1 and the GRU, so the agent learns
        #          to remember what the sub-heads need.  This changes the policy.
        #   True   a copy of the numbers of h (detached): the losses of the sub-heads change blame_fc1,
        #          the blame GRU and the sub-heads only, and fc1, the GRU and the Q head are trained by the
        #          TD loss alone, as in plain QMIX.
        # The learner trains the sub-heads' output at step t+1 on step t, so they judge a step with its
        # outcome in view.
        #   whether : one logit, "the team did worse than predicted at step t by more than a fixed threshold"
        #             (the TD error is above the setting whether_threshold)
        #   who     : one logit per agent, "this agent has the largest mixer weight at step t"
        self.n_blame_outputs = args.n_blame_outputs
        if self.n_blame_outputs > 0:
            # Built after fc2 from a bookmarked RNG state, which is then restored, so that everything
            # built later (the mixer) and every exploration draw are identical to plain QMIX.
            rng_state = th.get_rng_state()
            self.whether = nn.Linear(args.hidden_dim, 1)
            self.who = nn.Linear(args.hidden_dim, args.n_agents)
            self.blame_fc1 = nn.Linear(input_shape, args.hidden_dim)
            # its input is [ blame_fc1's output | h ], twice hidden_dim wide
            self.blame_rnn = nn.GRUCell(2 * args.hidden_dim, args.hidden_dim)
            th.set_rng_state(rng_state)

    def blame_parameters(self):
        """Out: the list of the parameters that only the losses of the two sub-heads train: blame_fc1, the
        blame GRU and the two sub-heads.  Empty without blame heads."""
        if self.n_blame_outputs == 0:
            return []
        parameters = list(self.blame_fc1.parameters())
        parameters = parameters + list(self.blame_rnn.parameters())
        parameters = parameters + list(self.whether.parameters())
        parameters = parameters + list(self.who.parameters())
        return parameters

    def init_hidden(self):
        # make hidden states on same device as model
        # With blame heads the hidden state of an agent is [ h | h_blame ], twice as wide.
        if self.n_blame_outputs > 0:
            return self.fc1.weight.new(1, 2 * self.args.hidden_dim).zero_()
        return self.fc1.weight.new(1, self.args.hidden_dim).zero_()

    def forward(self, inputs, hidden_state):
        x = F.relu(self.fc1(inputs))
        hidden_dim = self.args.hidden_dim
        if self.n_blame_outputs > 0:
            # one row per agent of every episode: [ h | h_blame ]
            both = hidden_state.reshape(-1, 2 * hidden_dim)
            h_in = both[:, :hidden_dim]
            h_blame_in = both[:, hidden_dim:]
        else:
            h_in = hidden_state.reshape(-1, hidden_dim)
        if self.args.use_rnn:
            h = self.rnn(x, h_in)
        else:
            h = F.relu(self.rnn(x))
        q = self.fc2(h)
        if self.n_blame_outputs > 0:
            if self.args.blame_detach:
                # the blame GRU reads the numbers of h, and no gradient flows back into h
                h_for_blame = h.detach()
            else:
                h_for_blame = h
            x_blame = F.relu(self.blame_fc1(inputs))  # (batch * agents, hidden_dim)
            blame_in = th.cat([x_blame, h_for_blame], dim=1)  # (batch * agents, 2 * hidden_dim)
            h_blame = self.blame_rnn(blame_in, h_blame_in)  # (batch * agents, hidden_dim)
            whether_logit = self.whether(h_blame)  # (batch * agents, 1)
            who_logits = self.who(h_blame)  # (batch * agents, n_agents)
            # from here on q is the whole output row of an agent: [ Q | whether | who ]
            q = th.cat([q, whether_logit, who_logits], dim=1)
            # the hidden state handed to the next step: [ h | h_blame ]
            h = th.cat([h, h_blame], dim=1)
        return q, h

