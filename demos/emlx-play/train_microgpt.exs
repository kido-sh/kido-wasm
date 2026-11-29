{:ok, _} = Application.ensure_all_started(:emlx)
Nx.global_default_backend({EMLX.Backend, device: :gpu})
Nx.Defn.global_default_options(compiler: EMLX)

defmodule MicroGPTTrainer do
  import Nx.Defn

  @n_embd 64
  @n_head 4
  @n_layer 2
  @block_size 64
  @head_dim div(@n_embd, @n_head)
  @inv_sqrt_head_dim 1.0 / :math.sqrt(div(@n_embd, @n_head))

  @corpus """
  To be, or not to be, that is the question:
  Whether 'tis nobler in the mind to suffer
  The slings and arrows of outrageous fortune,
  Or to take arms against a sea of troubles
  And by opposing end them. To die, to sleep,
  No more; and by a sleep to say we end
  The heart-ache and the thousand natural shocks
  That flesh is heir to: 'tis a consummation
  Devoutly to be wish'd. To die, to sleep;
  To sleep, perchance to dream: ay, there's the rub!

  All the world's a stage,
  And all the men and women merely players;
  They have their exits and their entrances,
  And one man in his time plays many parts,
  His acts being seven ages.

  O Romeo, Romeo, wherefore art thou Romeo?
  Deny thy father and refuse thy name;
  Or, if thou wilt not, be but sworn my love,
  And I'll no longer be a Capulet.
  What's in a name? That which we call a rose
  By any other word would smell as sweet.

  Shall I compare thee to a summer's day?
  Thou art more lovely and more temperate:
  Rough winds do shake the darling buds of May,
  And summer's lease hath all too short a date.
  So long as men can breathe or eyes can see,
  So long lives this, and this gives life to thee.

  We are such stuff as dreams are made on,
  And our little life is rounded with a sleep.
  What's past is prologue; what to come,
  In yours and my discharge.

  Out, out, brief candle!
  Life's but a walking shadow, a poor player
  That struts and frets his hour upon the stage
  And then is heard no more.
  """

  def vocab do
    chars =
      @corpus
      |> String.to_charlist()
      |> Enum.uniq()
      |> Enum.sort()

    chars
  end

  def init_params(vocab_size, seed \\ 42) do
    key = Nx.Random.key(seed)
    {wte, key} = Nx.Random.normal(key, 0.0, 0.08, shape: {vocab_size, @n_embd}, type: :f32)
    {wpe, key} = Nx.Random.normal(key, 0.0, 0.08, shape: {@block_size, @n_embd}, type: :f32)

    {layers, _key} =
      Enum.map_reduce(0..(@n_layer - 1), key, fn _, k ->
        {wqkv, k} = Nx.Random.normal(k, 0.0, 0.08, shape: {@n_embd, @n_embd * 3}, type: :f32)
        {wo, k} = Nx.Random.normal(k, 0.0, 0.06, shape: {@n_embd, @n_embd}, type: :f32)
        {w1, k} = Nx.Random.normal(k, 0.0, 0.08, shape: {@n_embd, @n_embd * 2}, type: :f32)
        {w2, k} = Nx.Random.normal(k, 0.0, 0.06, shape: {@n_embd * 2, @n_embd}, type: :f32)

        layer = %{
          g1: Nx.broadcast(1.0, {@n_embd}),
          wqkv: wqkv,
          wo: wo,
          g2: Nx.broadcast(1.0, {@n_embd}),
          w1: w1,
          w2: w2
        }

        {layer, k}
      end)

    %{
      wte: wte,
      wpe: wpe,
      l0: Enum.at(layers, 0),
      l1: Enum.at(layers, 1),
      gf: Nx.broadcast(1.0, {@n_embd})
    }
  end

  defn rms_norm(x, g) do
    ms = Nx.mean(x * x, axes: [-1], keep_axes: true)
    x * Nx.rsqrt(ms + 1.0e-5) * g
  end

  defn block(x, layer, mask) do
    {b, t, c} = Nx.shape(x)
    h = rms_norm(x, layer.g1)
    qkv = Nx.dot(h, [2], layer.wqkv, [0])
    q = Nx.slice_along_axis(qkv, 0, c, axis: 2)
    k = Nx.slice_along_axis(qkv, c, c, axis: 2)
    v = Nx.slice_along_axis(qkv, c * 2, c, axis: 2)

    q = q |> Nx.reshape({b, t, @n_head, @head_dim}) |> Nx.transpose(axes: [0, 2, 1, 3])
    k = k |> Nx.reshape({b, t, @n_head, @head_dim}) |> Nx.transpose(axes: [0, 2, 1, 3])
    v = v |> Nx.reshape({b, t, @n_head, @head_dim}) |> Nx.transpose(axes: [0, 2, 1, 3])

    att = Nx.dot(q, [3], [0, 1], k, [3], [0, 1]) * @inv_sqrt_head_dim
    att = att + mask
    att_max = Nx.reduce_max(att, axes: [-1], keep_axes: true)
    att_exp = Nx.exp(att - att_max)
    att_w = att_exp / Nx.sum(att_exp, axes: [-1], keep_axes: true)

    y = Nx.dot(att_w, [3], [0, 1], v, [2], [0, 1])
    y = y |> Nx.transpose(axes: [0, 2, 1, 3]) |> Nx.reshape({b, t, c})
    x = x + Nx.dot(y, [2], layer.wo, [0])

    h2 = rms_norm(x, layer.g2)
    m = Nx.dot(h2, [2], layer.w1, [0])
    # Smooth GELU approximation using tanh
    m = 0.5 * m * (1.0 + Nx.tanh(0.7978845608 * (m + 0.044715 * m * m * m)))
    x + Nx.dot(m, [2], layer.w2, [0])
  end

  defn forward(params, idx, mask) do
    {_b, t} = Nx.shape(idx)
    tok = Nx.take(params.wte, idx, axis: 0)
    pos = Nx.slice_along_axis(params.wpe, 0, t, axis: 0)
    x = tok + pos
    x = block(x, params.l0, mask)
    x = block(x, params.l1, mask)
    x = rms_norm(x, params.gf)
    Nx.dot(x, [2], params.wte, [1])
  end

  defn loss_fn(params, x, y, mask) do
    logits = forward(params, x, mask)
    {b, t, v} = Nx.shape(logits)
    flat_logits = Nx.reshape(logits, {b * t, v})
    flat_y = Nx.reshape(y, {b * t})
    m = Nx.reduce_max(flat_logits, axes: [-1], keep_axes: true)
    shifted = flat_logits - m
    log_probs = shifted - Nx.log(Nx.sum(Nx.exp(shifted), axes: [-1], keep_axes: true))
    one_hot = Nx.equal(Nx.iota({v}), Nx.new_axis(flat_y, 1))
    -Nx.mean(Nx.sum(log_probs * one_hot, axes: [-1]))
  end

  defn train_step(params, m_state, v_state, x, y, mask, step, lr) do
    {loss, grads} = value_and_grad(params, fn p -> loss_fn(p, x, y, mask) end)
    b1 = 0.9
    b2 = 0.99
    eps = 1.0e-8
    bc1 = 1.0 - Nx.pow(b1, step)
    bc2 = 1.0 - Nx.pow(b2, step)

    {new_params, new_m, new_v} =
      update_tree(params, m_state, v_state, grads, b1, b2, eps, bc1, bc2, lr)

    {loss, new_params, new_m, new_v}
  end

  deftransformp update_tree(params, m_state, v_state, grads, b1, b2, eps, bc1, bc2, lr) do
    update_map(params, m_state, v_state, grads, b1, b2, eps, bc1, bc2, lr)
  end

  deftransformp update_map(p, m, v, g, b1, b2, eps, bc1, bc2, lr) when is_map(p) and not is_struct(p) do
    keys = Map.keys(p)

    Enum.reduce(keys, {%{}, %{}, %{}}, fn k, {ap, am, av} ->
      {np, nm, nv} = update_map(p[k], m[k], v[k], g[k], b1, b2, eps, bc1, bc2, lr)
      {Map.put(ap, k, np), Map.put(am, k, nm), Map.put(av, k, nv)}
    end)
  end

  deftransformp update_map(p, m, v, g, b1, b2, eps, bc1, bc2, lr) do
    nm = Nx.add(Nx.multiply(b1, m), Nx.multiply(Nx.subtract(1.0, b1), g))
    nv = Nx.add(Nx.multiply(b2, v), Nx.multiply(Nx.subtract(1.0, b2), Nx.multiply(g, g)))
    m_hat = Nx.divide(nm, bc1)
    v_hat = Nx.divide(nv, bc2)
    np = Nx.subtract(p, Nx.divide(Nx.multiply(lr, m_hat), Nx.add(Nx.sqrt(v_hat), eps)))
    {np, nm, nv}
  end

  def zero_like_tree(map) when is_map(map) and not is_struct(map) do
    Map.new(map, fn {k, v} -> {k, zero_like_tree(v)} end)
  end

  def zero_like_tree(t), do: Nx.broadcast(0.0, Nx.shape(t))

  def causal_mask(t) do
    rows = Nx.iota({t, 1})
    cols = Nx.iota({1, t})
    Nx.select(Nx.greater(cols, rows), -1.0e9, 0.0) |> Nx.reshape({1, 1, t, t})
  end

  def pack_weights(chars, params) do
    vocab_bin = :erlang.list_to_binary(chars)

    tensors = [
      params.wte,
      params.wpe,
      params.l0.g1,
      params.l0.wqkv,
      params.l0.wo,
      params.l0.g2,
      params.l0.w1,
      params.l0.w2,
      params.l1.g1,
      params.l1.wqkv,
      params.l1.wo,
      params.l1.g2,
      params.l1.w1,
      params.l1.w2,
      params.gf
    ]

    tensor_bin =
      tensors
      |> Enum.map(fn t -> t |> Nx.as_type(:f16) |> Nx.to_binary() end)
      |> IO.iodata_to_binary()

    header = <<"MGPT", 1::unsigned-little-16, length(chars)::unsigned-little-16, @n_embd::unsigned-little-16, @n_head::unsigned-little-16, @n_layer::unsigned-little-16, @block_size::unsigned-little-16>>
    header <> vocab_bin <> tensor_bin
  end

  def run(out_path) do
    chars = vocab()
    c2i = chars |> Enum.with_index() |> Map.new()
    i2c = chars |> Enum.with_index() |> Map.new(fn {c, i} -> {i, c} end)
    vocab_size = length(chars)
    ids = @corpus |> String.to_charlist() |> Enum.map(&Map.fetch!(c2i, &1))
    n = length(ids)
    IO.puts("MicroGPT corpus=#{n} chars, vocab=#{vocab_size}")

    # Build stride-1 sliding windows of length @block_size so every prefix is seen
    starts = Enum.to_list(0..(n - @block_size - 1))
    batch_size = 64
    IO.puts("Windows=#{length(starts)}, batch=#{batch_size}")

    all_x =
      Enum.map(starts, fn s -> Enum.slice(ids, s, @block_size) end)
      |> Nx.tensor(type: :s32)

    all_y =
      Enum.map(starts, fn s -> Enum.slice(ids, s + 1, @block_size) end)
      |> Nx.tensor(type: :s32)

    mask = causal_mask(@block_size)
    params = init_params(vocab_size)
    m_state = zero_like_tree(params)
    v_state = zero_like_tree(params)

    num_windows = length(starts)
    steps = 600

    {params, _, _} =
      Enum.reduce(1..steps, {params, m_state, v_state}, fn step, {p, m, v} ->
        # Pseudo-random strided batch indices covering the full corpus
        idxs =
          Enum.map(0..(batch_size - 1), fn j ->
            rem((step - 1) * 37 + j * 19, num_windows)
          end)
          |> Nx.tensor(type: :s32)

        bx = Nx.take(all_x, idxs, axis: 0)
        by = Nx.take(all_y, idxs, axis: 0)

        lr =
          cond do
            step > 480 -> 0.001
            step > 350 -> 0.0025
            true -> 0.005
          end

        {loss, np, nm, nv} = train_step(p, m, v, bx, by, mask, Nx.tensor(step * 1.0), Nx.tensor(lr))

        if rem(step, 100) == 0 or step == 1 do
          IO.puts("step=#{step} loss=#{Float.round(Nx.to_number(loss), 4)}")
        end

        {np, nm, nv}
      end)

    # Verify generation on several prompts
    for prompt <- ["To be, or ", "All the world", "O Romeo, ", "Shall I compare "] do
      gen = generate(params, c2i, i2c, prompt, 80)
      IO.puts("--- Prompt: #{inspect(prompt)} ---")
      IO.puts(gen)
    end

    bin = pack_weights(chars, params)
    File.mkdir_p!(Path.dirname(out_path))
    File.write!(out_path, bin)
    IO.puts("Wrote #{byte_size(bin)} bytes to #{out_path}")
  end

  def generate(params, c2i, i2c, prompt, count) do
    init_ids =
      prompt
      |> String.to_charlist()
      |> Enum.map(&Map.get(c2i, &1, Map.get(c2i, ?\s, 0)))

    final_ids =
      Enum.reduce(1..count, init_ids, fn _, acc ->
        ctx = Enum.take(acc, -@block_size)
        t = length(ctx)
        x = Nx.tensor([ctx], type: :s32)
        mask = causal_mask(t)
        logits = forward(params, x, mask)
        last = logits |> Nx.slice_along_axis(t - 1, 1, axis: 1) |> Nx.reshape({:auto})
        next_id = last |> Nx.argmax() |> Nx.to_number()
        acc ++ [next_id]
      end)

    final_ids |> Enum.map(&Map.fetch!(i2c, &1)) |> List.to_string()
  end
end

MicroGPTTrainer.run("/tmp/emlx-wasm-build/play_demo_src/microgpt.bin")
