# Run offline from the repository root with ruby tests/test_pr_events.rb.
require 'minitest/autorun'
require 'yaml'

class PrEventsTest < Minitest::Test
  WORKFLOWS = %w[ci native-baselines].to_h do |id|
    path = File.expand_path("../.github/workflows/#{id}.yml", __dir__)
    [id, YAML.safe_load(File.read(path))]
  end

  def test_workflow_and_job_names
    ci, native = WORKFLOWS.values_at('ci', 'native-baselines')
    assert_equal 'CI', ci['name']
    assert_equal 'Native baselines', native['name']
    assert_equal({ 'ci' => 'ci', 'fixtures' => 'LightGBM fixture contract' },
                 ci.fetch('jobs').transform_values { |job| job['name'] })
    assert_equal ['adapters'], native.fetch('jobs').keys
    assert_equal 'adapters', native.dig('jobs', 'adapters').fetch('name', 'adapters')
  end

  WORKFLOWS.each do |file, workflow|
    id = file.tr('-', '_')

    define_method("test_#{id}_pull_requests_only") do
      # Psych can decode the unquoted YAML key "on" as true.
      events = workflow.fetch('on') { workflow[true] }
      assert_equal ['pull_request'], events.keys
      filters = events['pull_request']
      assert_kind_of Hash, filters
      assert_equal ['branches'], filters.keys
      assert_equal %w[dev main], filters.fetch('branches').sort
    end

    define_method("test_#{id}_cancels_in_progress") do
      assert_equal true, workflow.dig('concurrency', 'cancel-in-progress')
    end
  end

  def test_groups_isolate_workflows_and_pull_requests
    groups = WORKFLOWS.values.product([17, 18]).map do |workflow, number|
      group = workflow.dig('concurrency', 'group')
      assert_kind_of String, group
      # Resolve context references in the parsed group. Run-specific keys
      # would prevent a new run from superseding the previous one.
      context = {
        'github.workflow' => workflow.fetch('name'),
        'github.event.pull_request.number' => number,
        'github.event.number' => number
      }
      group.gsub(/\$\{\{([^}]+)\}\}/) { context.fetch($1.strip) }.downcase
    end
    assert_equal 4, groups.uniq.size
  end
end
